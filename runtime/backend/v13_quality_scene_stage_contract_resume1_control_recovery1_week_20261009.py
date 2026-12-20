"""Stdlib prerequisites and resource accounting for the exact recovery1 source."""
import datetime, hashlib, json, os, shutil
from pathlib import Path
V = Path('/home/xlliu/SVFusionNet_work/v13')
TRAIN = 'TRAIN_quality_full_paired_training_20261008_recovery1'
AUDIT = 'TRAIN_quality_full_paired_training_integrity_20261008_recovery1'
RUN = 'quality_pair_scene_probabilities_resume1_week_20261009_1'
GUARD = RUN + '_guard'
GROUPS = ('SIM_validation', 'wholegenome_10x', 'wholegenome_5x', 'HG00733_native')
COUNTS = dict(zip(GROUPS, (4212, 112648, 78284, 150000)))
OUTER = datetime.datetime(2026, 10, 15, 12, 59, tzinfo=datetime.timezone.utc)
PRECHECK_SHA = 'bec8a32b26cef80cef0af0b10373aa44a508ace3347a94262a1dd254078df64e'
TRAIN_SOURCE = 'train_v13_TRAIN_quality_full_paired_durable_resume_recovery2_week_20261009.py'
TRAIN_SOURCE_SHA = 'c4af6b8b4d9a3b4c123ee7b1d3efee826ac42986765ffa52af198f8630266eb7'
AUDIT_SOURCE = 'audit_v13_TRAIN_quality_full_paired_training_durable_resume_week_20261009.py'
AUDIT_SOURCE_SHA = '81a43c40bd7262aa1a7aed4586c4636b01ce7e1948242e0a7af5ba03423583a6'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def validate_formal(training, audit, preflight, training_sha):
    if (not training['all_checks_passed'] or training['row_count'] != 171645
            or training['paired_steps'] != 10436 or training['physical_zero_loss_retained'] != 2620
            or training['new_labels'] or training['caller_performance_or_model_adoption']
            or any(training[k] for k in ['HG002_read','HG00733_read','SIM_validation_read'])
            or training['component_run'] != 'TRAIN_quality_frozen_full_components_20261008_1'
            or training['component_result_SHA256'] != 'c93c7f1de84f9f6825fd8fcf3d2fbaf494cc513a57df4b34751e6fada19c61f0'
            or training['independent_cache_audit_SHA256'] != 'f36ef2dfd96bf86ca5fd664903604fab0ecec1dd2ea8ef8478d1840f1b601dc3'
            or training['durable_resume_preflight_SHA256'] != PRECHECK_SHA
            or training['resumed_from_durable_steps'] != 2816):
        raise RuntimeError('Exact full four-epoch original source and durable resume')
    fields = ['all_checks_passed', 'all_durable_pair_optimizer_scope_and_final_identity_verified',
              'only192_existing_quality_entries_and1548_readout_changed',
              'all_other_core_native_geometry_alpha_BN_bitwise_original',
              'all171645_post_training_probabilities_independently_recomputed',
              'all_availability_outside_exact_original_probabilities']
    if (any(audit[k] is not True for k in fields) or audit['row_count'] != 171645
            or audit['paired_steps'] != 10436 or audit['physical_zero_loss_retained'] != 2620
            or audit['training_run'] != TRAIN or audit['source_training_result_SHA256'] != training_sha
            or audit['precommitted_training_source_SHA256'] != TRAIN_SOURCE_SHA
            or audit['caller_performance_or_model_adoption'] or audit['new_gradients_or_labels']
            or audit['HG002_read'] or audit['HG00733_read'] or audit['SIM_validation_read']):
        raise RuntimeError('Complete independent durable-resume training audit first')
    if (preflight['HG002_read'] or not preflight['all_checks_passed'] or preflight['durable_resume_step'] != 2816
            or not preflight['all_optimizer_moments_restored']
            or not preflight['RNG_sampler_exposure_prefix_reconstructed']
            or len(preflight['all_prefix_seals_read_only_reused']) != 12):
        raise RuntimeError('Actual immutable full optimizer/RNG prefix proof')

def formal_ready():
    for name in [TRAIN, 'TRAIN_quality_full_paired_training_guard_20261008_recovery1',
                 AUDIT, 'TRAIN_quality_full_paired_training_integrity_guard_20261008_recovery1']:
        state = json.loads((V / 'logs' / name / 'state.json').read_text())
        if state['status'] != 'COMPLETED' or any((Path('/proc') / str(state[k])).exists()
                for k in ['pid', 'child_pid'] if state.get(k)):
            raise RuntimeError('All formal training and independent audit processes actually complete and exited')
    for name, expected in [(TRAIN_SOURCE, TRAIN_SOURCE_SHA), (AUDIT_SOURCE, AUDIT_SOURCE_SHA)]:
        if sha(V / 'code' / name) != expected:
            raise RuntimeError('Actual precommitted resume and audit source SHA')
    tp = V / 'features' / TRAIN / 'full_paired_training_result.json'
    ap = V / 'features' / AUDIT / 'independent_paired_training_integrity.json'
    training, audit = json.loads(tp.read_text()), json.loads(ap.read_text())
    rp = Path(training['durable_resume_preflight_path'])
    if not rp.resolve().is_relative_to(V / 'features' / TRAIN) or sha(rp) != PRECHECK_SHA:
        raise RuntimeError('Exact immutable recovery preflight path and SHA')
    validate_formal(training, audit, json.loads(rp.read_text()), sha(tp))
    return {'training_result_SHA256': sha(tp), 'independent_training_audit_SHA256': sha(ap),
            'durable_resume_preflight_SHA256': PRECHECK_SHA, 'training_run': TRAIN}

def online_cpus():
    cpus = set()
    for part in Path('/sys/devices/system/cpu/online').read_text().strip().split(','):
        ends = part.split('-')
        cpus.update(range(int(ends[0]), int(ends[-1]) + 1))
    if not cpus:
        raise RuntimeError('Actual online CPU inventory required')
    return cpus

def proc_record(p):
    # /proc stat's comm can contain spaces and parentheses.
    raw = p.joinpath('stat').read_text(); fields = raw[raw.rfind(')') + 2:].split()
    cmd = p.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode(errors='replace')
    lines = p.joinpath('status').read_text().splitlines()
    return {'pid': int(p.name), 'uid': p.stat().st_uid, 'pgid': int(fields[2]),
            'start_ticks': int(fields[19]), 'cpu_ticks': int(fields[11]) + int(fields[12]),
            'cmdline': cmd, 'threads': len(list(p.joinpath('task').iterdir())),
            'RSS_GiB': next((int(x.split()[1]) for x in lines if x.startswith('VmRSS:')), 0) / 1048576}

def resource_snapshot():
    own = []; foreign_activity = {}; activity_visibility_complete = True
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            z = proc_record(p)
            if z['uid'] == os.geteuid() and str(V) in z['cmdline']:
                own.append(z)
            else:
                # Activity only, never retain or expose other people's commands.
                foreign_activity[(z['pid'], z['start_ticks'])] = (z['uid'], z['cpu_ticks'])
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            activity_visibility_complete = False
            continue
    online = online_cpus()
    return {'available_RAM_GiB': next(int(x.split()[1]) / 1048576 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')),
            'disk_GiB': shutil.disk_usage(V).free / 2 ** 30,
            'all_own_v13_threads': sum(z['threads'] for z in own),
            'all_own_v13_RSS_GiB': sum(z['RSS_GiB'] for z in own),
            'half_online_CPU_limit': len(online) // 2, 'online_CPUs': sorted(online),
            'actual_owned_members': own, 'other_activity_visibility_complete': activity_visibility_complete}, foreign_activity

def cpu_counters():
    counters = {}
    for line in Path('/proc/stat').read_text().splitlines():
        fields = line.split()
        if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
            times = [int(x) for x in fields[1:9]]  # guest already counted in user/nice
            counters[int(fields[0][3:])] = (sum(times), times[3] + times[4])
    return counters

def permitted_count(low_load, active_other_UIDs, half_limit, own_threads, live_workers):
    # Every worker has one computational torch thread, allow a second idle runtime thread.
    if own_threads > half_limit:
        raise RuntimeError('Actual own total thread limit exceeded')
    return min(4 if low_load and active_other_UIDs <= 2 else 1,
               live_workers, max(1, half_limit // 2 - 1))
