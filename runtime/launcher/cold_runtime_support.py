"""Python-level output isolation and unchanged project/retained-tmpfs guards.

This is not an OS sandbox. Reviewed C-extension paths remain part of the sealed
runtime contract, just as they do with the native CPython audit hook.
"""
import builtins
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

INSTALLED = False
CHILDREN = []
_COMPAT_HOOKS = None
_STANDARD_PATH_TYPE = type(Path())
_STANDARD_PATH_OPENER = getattr(_STANDARD_PATH_TYPE, '_opener', None)


def _is_standard_path_opener(opener, path):
    """Python 3.7 pathlib passes its own bound opener to io.open."""
    owner = getattr(opener, '__self__', None)
    if (_STANDARD_PATH_OPENER is None or type(owner) is not _STANDARD_PATH_TYPE
            or getattr(opener, '__func__', None) is not _STANDARD_PATH_OPENER):
        return False
    try:
        return owner == Path(os.fsdecode(path))
    except (TypeError, ValueError, OSError):
        return False


def _install_python_io_audit():
    """Provide the required file audit events on Python 3.7, without recursion.

    Keep original callables before replacing any of them. Later frozen caller
    hooks register through the same sys.addaudithook entry point and receive the
    same open/mutation events. Unsupported relative-descriptor and custom-opener
    forms fail closed rather than silently bypassing path checks.
    """
    global _COMPAT_HOOKS
    if _COMPAT_HOOKS is not None:
        return
    _COMPAT_HOOKS = []

    def add_hook(hook):
        if not callable(hook):
            raise TypeError('audit hook must be callable')
        _COMPAT_HOOKS.append(hook)

    def emit(event, args):
        for hook in tuple(_COMPAT_HOOKS):
            hook(event, args)

    def no_dir_fd(kwargs):
        for name in ('dir_fd', 'src_dir_fd', 'dst_dir_fd'):
            if kwargs.get(name) is not None:
                raise PermissionError('Descriptor-relative paths are forbidden: ' + name)

    def argument(args, kwargs, index, name, default=None):
        return args[index] if len(args) > index else kwargs.get(name, default)

    def open_wrapper(original):
        def opened(*args, **kwargs):
            path = argument(args, kwargs, 0, 'file')
            opener = argument(args, kwargs, 7, 'opener')
            if opener is not None and not _is_standard_path_opener(opener, path):
                raise PermissionError('Custom openers are forbidden in the isolated caller')
            mode = argument(args, kwargs, 1, 'mode', 'r')
            flags = 0
            if isinstance(mode, str):
                if any(c in mode for c in 'wax+'):
                    flags |= os.O_RDWR if '+' in mode else os.O_WRONLY
                if any(c in mode for c in 'wax'):
                    flags |= os.O_CREAT
                if 'w' in mode:
                    flags |= os.O_TRUNC
                if 'a' in mode:
                    flags |= os.O_APPEND
            emit('open', (path, mode, flags))
            return original(*args, **kwargs)
        return opened

    original_os_open = os.open

    def os_open(*args, **kwargs):
        no_dir_fd(kwargs)
        path = argument(args, kwargs, 0, 'path')
        flags = argument(args, kwargs, 1, 'flags', 0)
        emit('open', (path, None, flags))
        return original_os_open(*args, **kwargs)

    def mutation_wrapper(original, event, names):
        def changed(*args, **kwargs):
            no_dir_fd(kwargs)
            paths = tuple(argument(args, kwargs, i, name) for i, name in enumerate(names))
            if any(isinstance(p, int) for p in paths):
                raise PermissionError('Descriptor mutations cannot be resolved safely')
            emit(event, paths)
            return original(*args, **kwargs)
        return changed

    # Capture both originals before patching: pathlib uses io.open, while plain
    # open uses builtins.open. Delegation never looks up the patched counterpart.
    original_builtin_open, original_io_open = builtins.open, io.open
    standard_accessor = getattr(Path(), '_accessor', None)
    accessor_open = getattr(standard_accessor, 'open', None)
    builtins.open = open_wrapper(original_builtin_open)
    io.open = open_wrapper(original_io_open)
    os.open = os_open
    # Python 3.10 pathlib caches io.open in its standard accessor. Only replace
    # a cache whose identity is one of the captured originals, never a custom
    # accessor or the native-audit branch.
    if accessor_open is original_io_open:
        standard_accessor.open = io.open
    elif accessor_open is original_os_open:
        standard_accessor.open = os.open
    mutations = {
        'mkdir': ('os.mkdir', ('path',)),
        'remove': ('os.remove', ('path',)),
        'unlink': ('os.remove', ('path',)),
        'rmdir': ('os.rmdir', ('path',)),
        'chmod': ('os.chmod', ('path',)),
        'chown': ('os.chown', ('path',)),
        'lchmod': ('os.chmod', ('path',)),
        'lchown': ('os.chown', ('path',)),
        'utime': ('os.utime', ('path',)),
        'truncate': ('os.truncate', ('path',)),
        'rename': ('os.rename', ('src', 'dst')),
        'replace': ('os.replace', ('src', 'dst')),
        'symlink': ('os.symlink', ('src', 'dst')),
        'link': ('os.link', ('src', 'dst')),
    }
    for name, (event, names) in mutations.items():
        if hasattr(os, name):
            setattr(os, name, mutation_wrapper(getattr(os, name), event, names))
    sys.addaudithook = add_hook


def within(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()
    return path == root or root in path.parents


def proc_identity(pid):
    p = Path('/proc') / str(pid)
    try:
        raw = (p / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        return dict(PID=pid, UID=p.stat().st_uid, start_ticks=int(fields[19]),
                    cmd=(p / 'cmdline').read_bytes().hex())
    except (FileNotFoundError, ProcessLookupError):
        return None


def terminate_children():
    """Only exact still-owned processes launched by this process are signalled."""
    for child, identity in reversed(CHILDREN):
        if child.poll() is not None or identity != proc_identity(child.pid):
            continue
        if os.getpgid(child.pid) != child.pid:
            raise RuntimeError('Child lost its private process group')
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if identity == proc_identity(child.pid):
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)


def install_write_audit(root, legacy_root):
    root, legacy_root = Path(root).resolve(), Path(legacy_root).resolve()
    old_data = [legacy_root / x for x in ('features', 'logs', 'calls', 'evaluation', 'manifests', 'experiments')]

    def checked(path):
        if isinstance(path, int):
            return
        if not within(os.fsdecode(path), root):
            raise PermissionError('Output outside the new paper folder: ' + os.fsdecode(path))

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                checked(path)
            elif not within(path, root):
                if 'truth' in path.parts or any(path == p or p in path.parents for p in old_data):
                    raise PermissionError('Cold caller forbids truth or historical experiment inputs: ' + str(path))
        elif event in ('os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.chown', 'os.utime', 'os.truncate'):
            checked(args[0])
        elif event in ('os.rename', 'os.replace'):
            checked(args[0]); checked(args[1])
        elif event == 'os.symlink':
            checked(args[1])
        elif event == 'os.link':
            raise PermissionError('Hard links are forbidden in the isolated caller')

    if not callable(getattr(sys, 'addaudithook', None)):
        _install_python_io_audit()
    sys.addaudithook(audit)
    return audit


def install_process():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    root = Path(os.environ['SVF_PAPER_ROOT'])
    install_write_audit(root, os.environ['SVF_LEGACY_ROOT'])
    from v13_physical_runtime_no_global_deadline_20261017 import Runtime
    original_init = Runtime.__init__

    def guarded_init(self, seconds, memory_gib):
        original_init(self, seconds, memory_gib)
        runtime_dir = os.environ['SVF_ADAPTED_RUNTIME']
        if runtime_dir in sys.path: sys.path.remove(runtime_dir)
        sys.path.insert(0, runtime_dir)
        from resource_snapshot_fast_20261102 import install
        from tmpfs_physical_input_guard import TmpfsInputGuard
        install(self)
        scope = json.loads(Path(os.environ['SVF_VOLATILE_SCOPE']).read_text())
        volatile = TmpfsInputGuard.attach(self, scope.get('volatile_storage', scope))
        original_check = self.check
        live_snapshot = self.snapshot
        snapshot_cache = dict(at=-float('inf'), value=None, scans=0, hits=0)

        def shared_snapshot():
            now = time.monotonic()
            if snapshot_cache['value'] is None or now - snapshot_cache['at'] >= 2:
                snapshot_cache['value'] = live_snapshot()
                snapshot_cache['at'] = now
                snapshot_cache['scans'] += 1
            else:
                snapshot_cache['hits'] += 1
            return snapshot_cache['value']

        self.snapshot = shared_snapshot
        self.resource_snapshot_cache = snapshot_cache

        def check(force=False):
            if force:
                snapshot_cache['at'] = -float('inf')
            result = original_check(force)
            # Mount/root/file identity, allocated tmpfs bytes and combined budget
            # are still checked on EVERY call. Only the project /proc snapshot
            # shares Runtime's existing maximum two-second sampling cadence.
            volatile.check()
            if len(list(Path('/proc/self/task').iterdir())) != 1:
                raise RuntimeError('Own half/thread1/RSS32/RAM32/disk30 protection')
            return result

        self.check = check
        self.retained_volatile_guard = volatile

    Runtime.__init__ = guarded_init
    popen = subprocess.Popen

    def launch(*args, **kwargs):
        # Reuse only the caller's already-open readable /dev/null stdin.
        # Do not grant any exception to the filesystem write audit.
        if kwargs.get('stdin') == subprocess.DEVNULL:
            import fcntl
            import stat
            info = os.fstat(0)
            mode = fcntl.fcntl(0, fcntl.F_GETFL) & os.O_ACCMODE
            if (not stat.S_ISCHR(info.st_mode) or
                    (os.major(info.st_rdev), os.minor(info.st_rdev)) != (1, 3) or
                    mode == os.O_WRONLY):
                raise PermissionError('DEVNULL launch requires readable /dev/null on fd 0; use < /dev/null')
            kwargs['stdin'] = 0
        child = popen(*args, **kwargs)
        identity = proc_identity(child.pid)
        if identity is not None:
            CHILDREN.append((child, identity))
        return child

    subprocess.Popen = launch

    def interrupted(sig, _frame):
        raise RuntimeError('Isolated cold caller interrupted: ' + str(sig))

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)


def make_runtime(root, volatile_scope, cpu=15, memory_gib=8, sample='HG002', legacy_root='/home/xlliu/SVFusionNet_work/v13'):
    """Shared one-thread controller guard, including retained tmpfs on check()."""
    root = Path(root).resolve()
    for name in ('tmp', 'cache'):
        (root / name).mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'), TORCH_HOME=str(root / 'cache'), SVF_PAPER_ROOT=str(root), SVF_LEGACY_ROOT=str(legacy_root),
        SVF_VOLATILE_SCOPE=str(Path(volatile_scope).resolve()), SVF_SAMPLE=sample,
        SVF_ADAPTED_RUNTIME=str(Path(__file__).resolve().parent),
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(legacy_root) / 'code')]
    install_process()
    from v13_physical_runtime_no_global_deadline_20261017 import Runtime
    runtime = Runtime(None, memory_gib)
    os.sched_setaffinity(0, {cpu})
    return runtime
