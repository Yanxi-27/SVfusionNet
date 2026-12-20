"""Bounded conditional parallel full-input scoring, no caller adoption or training."""
import datetime, json, os, signal, subprocess, sys, time
from pathlib import Path
V = Path('/home/xlliu/SVFusionNet_work/v13')
sys.path.insert(0, str(V / 'code'))
from v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009 import RUN, GUARD, GROUPS, COUNTS, OUTER, sha, formal_ready, proc_record, resource_snapshot, cpu_counters, permitted_count
RUN = 'quality_pair_scene_probability_integrity_missing_recovery1_week_20261009_1'
GUARD = RUN + '_guard'
PY = '/home/xlliu/miniconda3/envs/svfusionnet_new/bin/python'
WORKER = 'audit_v13_quality_four_scene_probabilities_missing_recovery1_terminal_control4_week_20261009.py'
SOURCE_PINS = {'v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009.py': 'aa485bf433dd96802f124eb10969db370e48ba44f049f10a602a76cf94dfd479', 'v13_quality_pair_full_input_inference_resume1_control_recovery1_week_20261009.py': 'ed455099f7661fcd12fe188ded3dc2f7120a2efcba9f7230edd019637ad3326a', 'audit_v13_quality_four_scene_probabilities_missing_recovery1_terminal_control4_week_20261009.py': '5e4599b41ae69b643b9fcd4b41a82d8c88683a1705702a21048ee67ee1c91ab2', 'v13_exact_stream_window_selection_week_20261009.py': '1be05539ee582f745b49e0261fa637c75777d5f85ceaf48274dfaa2c0385891a', 'v13_quality_scene_sparse_reuse_terminal_control3_week_20261009.py': 'd596c7fbc8539f23937afca6234cddaf37a564ae41c7f6b326268a4644141459', 'prepare_v13_quality_four_scene_missing_recovery1_control4_week_20261009.py': 'fcc779af9c7c6db5057e6be1856c5d563548745a242b908b9d529812c512b9ab', 'run_v13_quality_scene_missing_recovery1_guard_control4_week_20261009.py': '160acb94d46133a4814e25926b65bea62043bac3d5690d77b78f49c7ad2e6f80'}
os.nice(19)
os.sched_setaffinity(0, {7})
formal = formal_ready()
for name in ['quality_pair_scene_probabilities_resume1_missing_recovery1_week_20261009_1_guard']:
    prior = json.loads((V / 'logs' / name / 'state.json').read_text())
    if prior['status'] != 'COMPLETED' or any(((Path('/proc') / str(prior[k])).exists() for k in ['pid', 'child_pid'] if prior.get(k))):
        raise RuntimeError('All four original score groups completed and exited first')
score = json.loads((V / 'features' / 'quality_pair_scene_probabilities_resume1_missing_recovery1_week_20261009_1' / 'all_four_scene_probability_results.json').read_text())
if not score['all_checks_passed'] or score['four_scene_counts'] != COUNTS or score['formal_lineage'] != formal:
    raise RuntimeError('Exact complete four-scene source before independent audit')
for z in score['actual_group_results'].values():
    if z['status'] != 'COMPLETED' or (Path('/proc') / str(z['pid'])).exists() or sha(z['result_path']) != z['result_SHA256']:
        raise RuntimeError('Each actual score worker exited and result sealed')
for name, expected in SOURCE_PINS.items():
    if sha(V / 'code' / name) != expected:
        raise RuntimeError('Locked source SHA')
now = datetime.datetime.now(datetime.timezone.utc)
if (OUTER - now).total_seconds() < 14400:
    raise RuntimeError('Week authority covers entire new four-hour stage first')
L = V / 'logs' / GUARD
F = V / 'features' / RUN
W = V / 'logs' / RUN
if any((p.exists() for p in [L, F, W])):
    raise RuntimeError('New protected directories; preserve every earlier run')
L.mkdir()
F.mkdir()
W.mkdir()
deadline = now + datetime.timedelta(seconds=14400)
s = {'pid': os.getpid(), 'status': 'RUNNING', 'started_utc': now.isoformat(), 'deadline_utc': deadline.isoformat(), 'outer_deadline_utc': OUTER.isoformat(), 'CPU': [7], 'GPU_used': False, 'new_gradients_or_labels': False, 'HG002_read': False, 'truth_read': False, 'formal_lineage': formal, 'worker_run': RUN, 'fixed_max_workers': 4, 'total_own_actual_thread_limit': 'half_online_CPUs', 'available_RAM_min_GiB': 32, 'own_total_RSS_max_GiB': 32, 'disk_min_GiB': 30, 'all_old_deadlines_unchanged': True, 'workers': {}}

def save():
    p = L / 'state.tmp'
    p.write_text(json.dumps(s, indent=2))
    p.replace(L / 'state.json')
guard_id = proc_record(Path('/proc') / str(os.getpid()))
workers = {}
CPUs = {}
last_save = 0

def controls(groups, status='RUNNING'):
    c = {'run': RUN, 'status': status, 'guard_pid': os.getpid(), 'guard_start_ticks': guard_id['start_ticks'], 'deadline_utc': deadline.isoformat(), 'worker_group_CPUs': CPUs, 'permitted_groups': list(groups)}
    p = L / 'permits.tmp'
    p.write_text(json.dumps(c, indent=2))
    p.replace(L / 'permits.json')

def safe(r):
    if r['available_RAM_GiB'] < 32 or r['disk_GiB'] < 30 or r['all_own_v13_RSS_GiB'] > 32 or (r['all_own_v13_threads'] > r['half_online_CPU_limit']):
        raise RuntimeError('Actual all-own half-thread/RAM/disk/RSS protection')

def stop_own(group, child):
    if child.poll() is not None:
        return
    original = s['workers'][group]

    def verify():
        lead = proc_record(Path('/proc') / str(child.pid))
        if lead['uid'] != os.geteuid() or lead['pgid'] != child.pid or lead['start_ticks'] != original['start_ticks'] or (str(V / 'code' / WORKER) not in lead['cmdline']) or ('--group ' + group + ' ' not in lead['cmdline']):
            raise RuntimeError('Strict actual own command/UID/start/PGID required for stop')
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():
                continue
            try:
                z = proc_record(p)
                if z['pgid'] == child.pid and z['uid'] != os.geteuid():
                    raise RuntimeError('Foreign group member: refuse stop')
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
    verify()
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        verify()
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=10)

def activity(prev, cur, c0, c1):
    active = set()
    limit = max(1, int(os.sysconf('SC_CLK_TCK') * 0.05))
    for key, (uid, ticks) in cur.items():
        old = prev.get(key)
        if old and ticks - old[1] >= limit:
            active.add(uid)
    busy = {}
    for cpu, (total, idle) in c1.items():
        if cpu in c0 and total > c0[cpu][0]:
            busy[cpu] = 1 - (idle - c0[cpu][1]) / (total - c0[cpu][0])
    load = os.getloadavg()[0]
    low = bool(busy) and sum(busy.values()) / len(busy) < 0.5 and (load < len(busy) * 0.55)
    return (low, len(active), busy, load)
save()
try:
    r, prev = resource_snapshot()
    safe(r)
    c0 = cpu_counters()
    time.sleep(2)
    r, cur = resource_snapshot()
    safe(r)
    c1 = cpu_counters()
    low, other, busy, load = activity(prev, cur, c0, c1)
    low = low and r['other_activity_visibility_complete']
    occupied = {7}
    for member in r['actual_owned_members']:
        for t in (Path('/proc') / str(member['pid']) / 'task').iterdir():
            try:
                occupied.update(os.sched_getaffinity(int(t.name)))
            except ProcessLookupError:
                pass
    pool = sorted((c for c in r['online_CPUs'] if c not in occupied and c in busy), key=lambda c: (busy[c], c))
    if len(pool) < 4:
        raise RuntimeError('Four actually observed online unused affinity CPUs required')
    CPUs.update(dict(zip(GROUPS, pool[:4])))
    controls(GROUPS[:1])
    prev, c0 = (cur, c1)
    pending = list(GROUPS)
    while pending or any((p.poll() is None for p in workers.values())):
        if datetime.datetime.now(datetime.timezone.utc) >= deadline:
            raise RuntimeError('Fixed new four-hour deadline; sealed results retained')
        r, cur = resource_snapshot()
        safe(r)
        c1 = cpu_counters()
        low, other, busy, load = activity(prev, cur, c0, c1)
        low = low and r['other_activity_visibility_complete']
        prev, c0 = (cur, c1)
        live = [g for g, p in workers.items() if p.poll() is None]
        desired = permitted_count(low, other, r['half_online_CPU_limit'], r['all_own_v13_threads'], len(live) + len(pending))
        while pending and len(live) < desired and (r['all_own_v13_threads'] + 2 <= r['half_online_CPU_limit']):
            group = pending.pop(0)
            controls([*live, group])
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
            cmd = ['/usr/bin/ionice', '-c', '2', '-n', '7', PY, str(V / 'code' / WORKER), '--group', group, '--cpu', str(CPUs[group]), '--control-file', str(L / 'permits.json')]
            with (L / (group + '.worker.log')).open('xb') as log:
                p = subprocess.Popen(cmd, cwd=V, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            workers[group] = p
            z = proc_record(Path('/proc') / str(p.pid))
            s['workers'][group] = {'pid': p.pid, 'start_ticks': z['start_ticks'], 'CPU': [CPUs[group]], 'status': 'RUNNING'}
            live.append(group)
            r['all_own_v13_threads'] += 2
        controls(live[:desired])
        for group, p in workers.items():
            if p.poll() is not None and s['workers'][group]['status'] == 'RUNNING':
                state = json.loads((W / group / 'state.json').read_text())
                result_path = F / group / 'independent_full_scene_probabilities.json'
                if p.returncode != 0 or state['status'] != 'COMPLETED':
                    raise RuntimeError('Actual ' + group + ' scoring failed; preserve all sparse completed blocks')
                result = json.loads(result_path.read_text())
                if not result['all_checks_passed'] or result['row_count'] != COUNTS[group] or result['formal_durable_resume_lineage'] != formal or result['model_adopted']:
                    raise RuntimeError('Complete immutable group result required')
                s['workers'][group].update(status='COMPLETED', exit_code=p.returncode, result_path=str(result_path), result_SHA256=sha(result_path), row_count=result['row_count'])
        for z in r['actual_owned_members']:
            group = next((g for g, p in workers.items() if z['pgid'] == p.pid), None)
            if group is not None:
                for t in (Path('/proc') / str(z['pid']) / 'task').iterdir():
                    try:
                        if os.sched_getaffinity(int(t.name)) != {CPUs[group]} or os.getpriority(os.PRIO_PROCESS, int(t.name)) != 19:
                            raise RuntimeError('All actual scene worker threads exact own CPU/nice19')
                    except ProcessLookupError:
                        pass
        s.update(resources=r, active_other_UID_count=other, observed_load1=load, low_load=low, permitted_groups=live[:desired], pending_groups=pending)
        if time.monotonic() - last_save > 15:
            save()
            last_save = time.monotonic()
        time.sleep(2)
    for group, p in workers.items():
        if p.poll() is not None and s['workers'][group]['status'] == 'RUNNING':
            state = json.loads((W / group / 'state.json').read_text())
            result_path = F / group / 'independent_full_scene_probabilities.json'
            if p.returncode != 0 or state['status'] != 'COMPLETED':
                raise RuntimeError('Actual ' + group + ' scoring failed; preserve all sparse completed blocks')
            result = json.loads(result_path.read_text())
            if not result['all_checks_passed'] or result['row_count'] != COUNTS[group] or result['formal_durable_resume_lineage'] != formal or result['model_adopted']:
                raise RuntimeError('Complete immutable group result required')
            s['workers'][group].update(status='COMPLETED', exit_code=p.returncode, result_path=str(result_path), result_SHA256=sha(result_path), row_count=result['row_count'])
    if set(workers) != set(GROUPS) or any((z['status'] != 'COMPLETED' for z in s['workers'].values())):
        raise RuntimeError('All four full scenes complete and exited')
    if formal_ready() != formal:
        raise RuntimeError('Formal training source immutable through four-scene scoring')
    controls([], status='COMPLETED')
    out = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'all_checks_passed': True, 'four_scene_counts': COUNTS, 'actual_group_results': s['workers'], 'formal_lineage': formal, 'source_SHA256': SOURCE_PINS, 'every_row_whole_probability_independent_audit': True, 'BAM_residual_arithmetic_independent_second_scan': False, 'typed_caller_and27_benchmarks_complete': False, 'model_adopted': False, 'HG002_read': False, 'limitations': 'Full raw-input whole-probability independent audit only; typed caller/export/all27benchmarks remain required.'}
    with (F / 'all_four_scene_probability_integrity.json').open('x') as f:
        json.dump(out, f, indent=2)
    s.update(status='COMPLETED', result_path=str(F / 'all_four_scene_probability_integrity.json'))
    save()
except BaseException as e:
    for group, p in workers.items():
        if p.poll() is None:
            stop_own(group, p)
    controls([], status='FAILED')
    s.update(status='FAILED', error=str(e))
    save()
    raise
