"""Bound one exact, volatile physical BAM root in tmpfs plus project RSS."""
import os
from pathlib import Path
import stat

TMPFS_PARENT = Path('/dev/shm')
TMPFS_ROOT = TMPFS_PARENT/'xlliu_SVFusionNet_TRAIN_HG00514_10x_20261028_1'
MAX_BYTES = 12 * 1024**3
COMBINED_LIMIT_BYTES = 32 * 1024**3
ALLOWED_FILES = frozenset(('HG00514.nominal10x.bam.partial',
                           'HG00514.nominal10x.bam', 'HG00514.nominal10x.bam.bai'))


def require(value, message):
    if not value:
        raise ValueError(message)


def mount_identity(text, target='/dev/shm'):
    """Require the exact tmpfs mount; do not infer it from pathname alone."""
    found = []
    for line in text.splitlines():
        left, separator, right = line.partition(' - ')
        if not separator:
            continue
        fields, filesystem = left.split(), right.split()
        if len(fields) >= 6 and len(filesystem) >= 3 and fields[4] == target:
            found.append(dict(device=fields[2], mount=fields[4],
                              filesystem=filesystem[0], mount_id=fields[0],
                              writable='rw' in fields[5].split(',')))
    require(len(found) == 1 and found[0]['filesystem'] == 'tmpfs' and found[0]['writable'],
            'Exact writable /dev/shm tmpfs mount required')
    return found[0]


def current_RSS_bytes():
    # Runtime versions are not required to expose their resource module.
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def verify_budget(allocated_bytes, logical_bytes, snapshot, own_process_listed,
                  current_process_RSS_bytes=0):
    require(type(allocated_bytes) is int and type(logical_bytes) is int and
            allocated_bytes >= 0 and logical_bytes >= 0, 'Invalid tmpfs byte accounting')
    require(max(allocated_bytes, logical_bytes) <= MAX_BYTES,
            '12GiB volatile physical-input output cap exceeded')
    rss = int(snapshot['all_own_v13_RSS_GiB'] * 1024**3)
    if not own_process_listed:
        rss += current_process_RSS_bytes
    require(rss + allocated_bytes <= COMBINED_LIMIT_BYTES,
            'Combined own project RSS plus allocated tmpfs exceeds32GiB')
    require(snapshot['available_RAM_GiB'] >= 32,
            'Available RAM below unchanged32GiB reserve')
    require(snapshot['disk_GiB'] >= 506,
            'V disk below unchanged506GiB reserve')
    return dict(allocated_tmpfs_bytes=allocated_bytes, logical_tmpfs_bytes=logical_bytes,
                aggregate_own_RSS_bytes=rss, combined_own_RSS_and_tmpfs_bytes=rss+allocated_bytes,
                combined_limit_bytes=COMBINED_LIMIT_BYTES,
                original_resource_limits_unchanged=True)


class TmpfsInputGuard:
    @classmethod
    def attach(cls, runtime, receipt):
        require(receipt.get('path') == str(TMPFS_ROOT) and receipt.get('durable_on_reboot') is False and
                receipt.get('maximum_output_bytes') == MAX_BYTES and
                receipt.get('aggregate_RSS_plus_tmpfs_limit_bytes') == COMBINED_LIMIT_BYTES,
                'Exact sealed volatile-input root required')
        guard = cls.__new__(cls)
        guard.rt = runtime
        guard._runtime_check = runtime.check
        guard.identity = receipt['root_identity']
        require(set(guard.identity) == {'device','inode','UID'} and
                all(type(value) is int and value >= 0 for value in guard.identity.values()) and
                guard.identity['UID'] == os.getuid(), 'Exact own volatile root identity required')
        guard.mount = mount_identity(Path('/proc/self/mountinfo').read_text())
        require(guard.mount == receipt['mount'], 'Volatile-input mount identity changed')
        guard.check()
        return guard

    @staticmethod
    def preflight(runtime):
        require(TMPFS_PARENT.resolve() == TMPFS_PARENT and not TMPFS_PARENT.is_symlink(),
                'Literal /dev/shm mount path required')
        mount = mount_identity(Path('/proc/self/mountinfo').read_text())
        parent_stat = TMPFS_PARENT.stat()
        require(mount['device'] == '%d:%d' % (os.major(parent_stat.st_dev), os.minor(parent_stat.st_dev)),
                'tmpfs mount device changed')
        require(not TMPFS_ROOT.exists() and not TMPFS_ROOT.is_symlink(),
                'Volatile root already exists; inspect prior owned input, never overwrite')
        capacity = os.statvfs(TMPFS_PARENT)
        require(capacity.f_bavail*capacity.f_frsize >= MAX_BYTES,
                'Need12GiB free on certified tmpfs before writing')
        runtime.check()
        snapshot, _ = runtime.snapshot()
        listed = any(x['pid'] == os.getpid() for x in snapshot['actual_owned_members'])
        accounting = verify_budget(MAX_BYTES, MAX_BYTES, snapshot, listed, current_RSS_bytes())
        return dict(mount=mount,parent_device=parent_stat.st_dev,reserved_accounting=accounting)

    def __init__(self, runtime):
        self.rt = runtime
        self._runtime_check = runtime.check
        preflight = self.preflight(runtime)
        TMPFS_ROOT.mkdir(mode=0o700)
        identity = TMPFS_ROOT.stat()
        require(identity.st_dev == preflight['parent_device'] and identity.st_uid == os.getuid() and
                stat.S_ISDIR(identity.st_mode) and stat.S_IMODE(identity.st_mode) == 0o700,
                'Private same-device tmpfs directory required')
        self.identity = dict(device=identity.st_dev, inode=identity.st_ino, UID=identity.st_uid)
        self.mount = preflight['mount']
        self.check()

    def check(self):
        # Capture the supplied check before consumers add their own wrapper.
        self._runtime_check()
        require(TMPFS_ROOT.resolve() == TMPFS_ROOT and not TMPFS_ROOT.is_symlink(),
                'Volatile input root changed or symlinked')
        require(mount_identity(Path('/proc/self/mountinfo').read_text()) == self.mount,
                'Volatile input tmpfs mount identity changed')
        root = TMPFS_ROOT.stat()
        require(dict(device=root.st_dev, inode=root.st_ino, UID=root.st_uid) == self.identity and
                root.st_uid == os.getuid() and root.st_dev == TMPFS_PARENT.stat().st_dev and
                stat.S_ISDIR(root.st_mode) and stat.S_IMODE(root.st_mode) == 0o700,
                'Volatile input root identity/permissions changed')
        allocated, logical = root.st_blocks*512, 0
        for child in TMPFS_ROOT.iterdir():
            info = child.lstat()
            require(child.name in ALLOWED_FILES and stat.S_ISREG(info.st_mode) and
                    info.st_dev == root.st_dev and info.st_uid == os.getuid() and
                    info.st_nlink == 1, 'Unexpected linked/foreign/non-file tmpfs entry')
            allocated += info.st_blocks*512
            logical += info.st_size
        snapshot, _ = self.rt.snapshot()
        listed = any(x['pid'] == os.getpid() for x in snapshot['actual_owned_members'])
        return verify_budget(allocated, logical, snapshot, listed,
                             current_RSS_bytes())

    def receipt(self):
        return dict(path=str(TMPFS_ROOT), root_identity=self.identity,
                    mount=self.mount, accounting=self.check(),
                    durable_on_reboot=False, storage='tmpfs RAM-backed actual indexed BAM',
                    maximum_output_bytes=MAX_BYTES,
                    aggregate_RSS_plus_tmpfs_limit_bytes=COMBINED_LIMIT_BYTES)
