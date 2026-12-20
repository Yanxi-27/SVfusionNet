"""Independent all-row raw full-forward audit of the sealed probability stage.
Reads every original raw NPZ/relation/trace and re-runs all three whole models.
Corrected quality is checked against sealed inputs; BAM residual arithmetic is
not independently re-scanned in this stage. No truth, labels or gradients.
"""
import argparse, datetime, hashlib, json, os, resource, shutil, sys, time, zipfile
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--group', required=True, choices=['SIM_validation', 'wholegenome_10x', 'wholegenome_5x', 'HG00733_native'])
ap.add_argument('--cpu', required=True, type=int)
ap.add_argument('--control-file', required=True)
arg = ap.parse_args()
os.nice(19)
os.sched_setaffinity(0, {arg.cpu})
resource.setrlimit(resource.RLIMIT_AS, (8 * 2 ** 30, 8 * 2 ** 30))
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
V = Path('/home/xlliu/SVFusionNet_work/v13')
RUN = 'quality_pair_scene_probability_integrity_missing_recovery1_week_20261009_1'
SCORE_RUN = 'quality_pair_scene_probabilities_resume1_missing_recovery1_week_20261009_1'
F = V / 'features' / RUN / arg.group
L = V / 'logs' / RUN / arg.group
beg = time.monotonic()
if F.exists() or L.exists():
    raise RuntimeError('New independent group audit only; all old evidence preserved')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def safety():
    if guard_identity is not None:
        control_state()
    if time.monotonic() - beg > 14280 or datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime(2026, 10, 15, 12, 59, tzinfo=datetime.timezone.utc):
        raise RuntimeError('Fixed audit14280s/week protection')
    if next((int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) < 32 * 1048576 or shutil.disk_usage(V).free < 30 * 2 ** 30:
        raise RuntimeError('Fixed RAM/disk protection')
CONTROL = Path(arg.control_file)
if CONTROL != V / 'logs' / (RUN + '_guard') / 'permits.json':
    raise RuntimeError('Explicit protected stage permit only')
guard_identity = None

def control_state():
    global guard_identity
    from v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009 import proc_record
    c = json.loads(CONTROL.read_text())
    if c['run'] != RUN or c['status'] != 'RUNNING' or c['worker_group_CPUs'].get(arg.group) != arg.cpu:
        raise RuntimeError('Actual live guard and exact disjoint group/CPU permit')
    gp = Path('/proc') / str(c['guard_pid'])
    rec = proc_record(gp)
    if rec['uid'] != os.geteuid() or rec['start_ticks'] != c['guard_start_ticks'] or str(V / 'code/run_v13_quality_scene_probability_integrity_guard_missing_recovery1_terminal_control4_week_20261009.py') not in rec['cmdline']:
        raise RuntimeError('Verified actual own guard identity')
    if guard_identity is None:
        guard_identity = (c['guard_pid'], c['guard_start_ticks'], c['deadline_utc'])
    elif guard_identity != (c['guard_pid'], c['guard_start_ticks'], c['deadline_utc']):
        raise RuntimeError('No guard/deadline replacement or extension')
    if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(c['deadline_utc']):
        raise RuntimeError('Fixed stage deadline including all block-boundary waits')
    return c

def wait_permit():
    while True:
        safety()
        c = control_state()
        if arg.group in c['permitted_groups']:
            s['stage'] = 'full_raw_input_scoring'
            save()
            return
        s['stage'] = 'waiting_at_sealed_block_boundary'
        save()
        time.sleep(2)
sys.path.insert(0, '/home/xlliu/SVFusionNet_code')
sys.path.insert(0, str(V / 'code'))
from v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009 import formal_ready
from v13_quality_pair_full_input_inference_resume1_control_recovery1_week_20261009 import FullInputQualityPair, ARMS
for name, expected_source_SHA in {'v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009.py': 'aa485bf433dd96802f124eb10969db370e48ba44f049f10a602a76cf94dfd479', 'v13_quality_pair_full_input_inference_resume1_control_recovery1_week_20261009.py': 'ed455099f7661fcd12fe188ded3dc2f7120a2efcba9f7230edd019637ad3326a'}.items():
    if sha(V / 'code' / name) != expected_source_SHA:
        raise RuntimeError('Exact independent audit input sources')
safety()
control_state()
formal = formal_ready()
for name in [SCORE_RUN + '_guard']:
    state = json.loads((V / 'logs' / name / 'state.json').read_text())
    if state['status'] != 'COMPLETED' or any(((Path('/proc') / str(state[k])).exists() for k in ['pid', 'child_pid'] if state.get(k))):
        raise RuntimeError('Complete score guard/root actually exited first')
source_path = V / 'features' / SCORE_RUN / arg.group / 'full_scene_quality_probabilities.json'
source_SHA = sha(source_path)
source = json.loads(source_path.read_text())
state = json.loads((V / 'logs' / SCORE_RUN / arg.group / 'state.json').read_text())
if state['status'] != 'COMPLETED' or (Path('/proc') / str(state['pid'])).exists() or (not source['all_checks_passed']) or (source['formal_durable_resume_lineage'] != formal):
    raise RuntimeError('Exact complete and exited score group')
import numpy as np, torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
pair = FullInputQualityPair(V, 'TRAIN_quality_full_paired_training_20261008_recovery1')
if not F.parent.exists() or not L.parent.exists():
    raise RuntimeError('Independent protected guard creates stage roots first')
F.mkdir()
L.mkdir()
(F / 'chunks').mkdir()
s = {'pid': os.getpid(), 'status': 'RUNNING', 'CPU': [arg.cpu], 'group': arg.group, 'completed_rows': 0, 'GPU_used': False, 'truth_read': False, 'HG002_read': False, 'new_gradients_or_labels': False}

def save():
    p = L / 'state.tmp'
    p.write_text(json.dumps(s, indent=2))
    p.replace(L / 'state.json')
save()
wait_permit()
WG = 'wholegenome_lowdepth_20261007_1'
if arg.group.startswith('wholegenome_'):
    level = arg.group.split('_')[-1]
    manifest = V / 'manifests' / WG / (level + '.call.jsonl')
    trace = V / 'features' / WG / level / ('V13_' + level + '_existing_fraction015_q30.predictions.npz')
    relpath = V / 'features' / WG / level / 'relations.npz'
    bam_path = str(V / 'data' / WG / ('HG00733.' + level + '.bam'))
    expected = {'10x': 112648, '5x': 78284}[level]
elif arg.group == 'HG00733_native':
    manifest = V / 'manifests/pilot_call_data_20261007_parallel1/call_HG00733.jsonl'
    trace = V / 'features/scoring_trace_20261007_1/HG00733.all150k.predictions.npz'
    relpath = V / 'features/pilot_call_data_20261007_parallel1/call_HG00733.npz'
    expected = 150000
    bam_path = '/home/xlliu/SVFusionNet_data_grch38/bam/HG00733.hifi.hg38.bam'
else:
    manifest = V / 'manifests/chain_output_audit_20261007_1/call_SIM_validation.chain.jsonl'
    trace = V / 'features/repaired_export_verification_20261007_1/SIM_validation.trace.npz'
    relpath = V / 'features/sim_validation_full_pool_audit_20261007_1/relations.npz'
    expected = 4212
    bam_path = str(V.parent / 'training_v11/sim/bndfix4_20260916/validation/reads_hifi_sample_20260917_30x/sim_validation.bam')
retain = V / 'features/readout_only_conditioned_evaluation_20261007_1' / (arg.group + '.retained.probabilities.npz')
if source['row_count'] != expected:
    raise RuntimeError('Every original group key, no truncation')
for path, expected_SHA in source['all_source_files_SHA256'].items():
    if sha(path) != expected_SHA:
        raise RuntimeError('Immutable original full source through score/audit')
with np.load(trace, allow_pickle=False) as z:
    keys = z['candidate_keys'].copy()
    native = z['probabilities'].copy()
    geometry = {k: z[k].copy() for k in ['bp_bin_logits', 'len_bin_logits', 'bp_residual', 'len_residual']}
    raw_quality = z['relation_quality_input'].copy() if 'relation_quality_input' in z.files else None
if raw_quality is None:
    with np.load(V / 'features/relation_eventness_probe_20261007_1/call.frozen_relation_outputs.npz', allow_pickle=False) as z:
        if not np.array_equal(keys, z['candidate_keys']) or not np.allclose(native, z['base_probabilities'], atol=2e-06, rtol=0):
            raise RuntimeError('Full native trace identity')
        raw_quality = z['relation_quality_input'].copy()
with np.load(retain, allow_pickle=False) as z:
    if not np.array_equal(keys, z['candidate_keys']):
        raise RuntimeError('All retained keys')
    retained = z['probabilities'].copy()
if len(keys) != expected or len(set(keys)) != expected:
    raise RuntimeError('Every original unique key')

def header(f):
    v = np.lib.format.read_magic(f)
    if v == (1, 0):
        return np.lib.format.read_array_header_1_0(f)
    if v == (2, 0):
        return np.lib.format.read_array_header_2_0(f)
    raise RuntimeError('Original numeric NPY version')

class ZipRows:

    def __init__(self, path, name):
        self.archive = zipfile.ZipFile(path)
        self.f = self.archive.open(name + '.npy')
        self.shape, order, self.dtype = header(self.f)
        if order or self.dtype.hasobject:
            raise RuntimeError('Original C order typed relation rows')
        self.origin = self.f.tell()
        self.size = int(np.prod(self.shape[1:])) * self.dtype.itemsize

    def row(self, i):
        if not 0 <= i < self.shape[0]:
            raise RuntimeError('Complete saved row index')
        self.f.seek(self.origin + i * self.size)
        b = self.f.read(self.size)
        if len(b) != self.size:
            raise RuntimeError('Untruncated saved row')
        return np.frombuffer(b, self.dtype).copy().reshape(self.shape[1:])
rels = {name: ZipRows(relpath, name) for name in ['candidate_keys', 'relations', 'padding_mask', 'available']}
errors = {}
cursor = 0
receipts = []
changed = 0
endpoint_records = 0

def array_SHA(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def error(name, a, b):
    if a.shape != b.shape or not torch.isfinite(a).all() or (not torch.isfinite(b).all()):
        raise RuntimeError('Actual all-row finite dimensions')
    value = float((a - b).abs().max())
    errors[name] = max(value, errors.get(name, 0))
    if value > 0.0002:
        raise RuntimeError('Independent full probability or normalized quality2e-4: ' + name)

@torch.inference_mode()
def independently_forward(batch, block, first):
    ids = np.asarray([x['index'] for x in batch])
    av = torch.from_numpy(np.asarray([x['available'] for x in batch], bool))
    im, tok, cov, rel, pad = [torch.from_numpy(np.stack([x[k] for x in batch])) for k in ['image', 'tokens', 'coverage', 'relations', 'padding']]
    corrected = torch.from_numpy(np.stack([x['corrected'] for x in batch]))
    qraw = torch.from_numpy(raw_quality[ids])
    q = (qraw - pair.hc['mu']) / pair.hc['sd']
    deltas = []
    hook = pair.base.relation_adapter.register_forward_hook(lambda m, a, out: deltas.append(out.detach().clone()))
    try:
        orig = pair.base(im, tok, coverage_features=cov, relations=rel, relation_padding_mask=pad, relation_available=av)
    finally:
        hook.remove()
    if len(deltas) != 1:
        raise RuntimeError('One complete original adapter forward')
    actualq = torch.cat([deltas[0], (~pad).float().mean(1)[:, None]], 1)
    error('original_raw_quality', actualq, qraw)
    error('original_normalized_quality', (actualq - pair.hc['mu']) / pair.hc['sd'], q)
    error('original_native', torch.softmax(orig['logits'], 1), torch.from_numpy(native[ids]))
    retained_t = torch.from_numpy(retained[ids])
    old = torch.softmax(torch.log_softmax(orig['logits'], 1) + pair.old_head(q) * av[:, None], 1)
    error('original_final', torch.where(av[:, None], old, retained_t), retained_t)
    loc = ids - first
    if not np.array_equal(block['retained'][loc], retained[ids]) or not np.array_equal(block['retained_raw_branch'][loc], retained[ids]):
        raise RuntimeError('Retained original saved probabilities exact')
    for arm in ARMS:
        inp = im if arm == ARMS[0] else corrected
        whole = pair.models[arm](inp, tok, coverage_features=cov, relations=rel, relation_padding_mask=pad, relation_available=av)
        branch = torch.softmax(torch.log_softmax(whole['logits'], 1) + pair.heads[arm](q) * av[:, None], 1)
        pp = torch.where(av[:, None], branch, retained_t)
        saved = torch.from_numpy(block[arm][loc])
        raw_saved = torch.from_numpy(block[arm + '_raw_branch'][loc])
        error(arm + '_complete_whole_model', pp, saved)
        error(arm + '_raw_complete_whole_model', branch, raw_saved)
        if not torch.equal(saved[~av], retained_t[~av]) or torch.any(saved < 0) or torch.any(saved > 1) or (not torch.allclose(saved.sum(1), torch.ones(len(ids)), atol=2e-05, rtol=0)):
            raise RuntimeError('Every six-class score normalized and av exterior exact')
try:
    with manifest.open() as rows:
        for num, chunk in enumerate(source['all_sealed_chunks']):
            safety()
            wait_permit()
            lo = chunk['first_row']
            hi = chunk['end_row']
            path, jp = (Path(chunk['path']), Path(chunk['receipt_path']))
            if lo != cursor or hi != min(expected, lo + 256) or (not path.resolve().is_relative_to(V / 'features' / SCORE_RUN / arg.group / 'chunks')) or (not jp.resolve().is_relative_to(path.parent)) or (sha(path) != chunk['NPZ_SHA256']) or (sha(jp) != chunk['receipt_SHA256']):
                raise RuntimeError('Every closed score block contiguous and SHA immutable')
            receipt = json.loads(jp.read_text())
            with np.load(path, allow_pickle=False) as z:
                block = {k: z[k].copy() for k in z.files}
            if receipt['first_row'] != lo or receipt['end_row'] != hi or receipt['NPZ_SHA256'] != chunk['NPZ_SHA256'] or (len(receipt['cases']) != hi - lo) or (not np.array_equal(block['candidate_keys'], keys[lo:hi])) or (not np.array_equal(block['global_rows'], np.arange(lo, hi))):
                raise RuntimeError('Every sealed key/index/receipt')
            for name, g in geometry.items():
                if not np.array_equal(block['original_geometry_' + name], g[lo:hi]):
                    raise RuntimeError('All geometry exactly original trace')
            batch = []
            for j, case in enumerate(receipt['cases']):
                i = lo + j
                r = json.loads(next(rows))
                path = Path(r['npz_path'])
                if r['v13_relation_key'] != str(keys[i]) or int(r['v13_relation_index']) != i or r['v13_bam'] != bam_path or (case['global_row'] != i) or (case['key'] != str(keys[i])) or (case['raw_NPZ_path'] != str(path)) or (sha(path) != case['raw_NPZ_SHA256']):
                    raise RuntimeError('Every immutable original raw path/key/BAM source')
                with np.load(path, allow_pickle=False) as z:
                    im = z['image'].copy()
                    tok = z['tokens'].copy()
                    cov = z['coverage_features'].copy()
                if sha(path) != case['raw_NPZ_SHA256']:
                    raise RuntimeError('Original raw file remains immutable after audit read')
                cov[5:8] = 0
                relation = {k: z.row(i) for k, z in rels.items()}
                av = bool(relation['available'])
                if str(relation['candidate_keys']) != str(keys[i]) or block['available'][j] != av or (not np.array_equal(block['original_quality'][j], im[:, 12])):
                    raise RuntimeError('Every original relation availability and old quality bitwise')
                if im.shape != (128, 22) or tok.shape != (1024, 18) or cov.shape != (20,) or (block['corrected_quality'][j].shape != (128,)):
                    raise RuntimeError('Original full input dimensions')
                corrected = im.copy()
                corrected[:, 12] = block['corrected_quality'][j]
                if not np.array_equal(corrected[im[:, 21] == 0], im[im[:, 21] == 0]):
                    raise RuntimeError('All original padding unchanged')
                arrays = {'original_image': im, 'corrected_image': corrected, 'tokens': tok, 'context': cov, 'relations': relation['relations'], 'padding_mask': relation['padding_mask']}
                if any((array_SHA(a) != case['input_arrays_SHA256'][k] for k, a in arrays.items())):
                    raise RuntimeError('All actual full input arrays match sealed science input SHA')
                if not all((np.isfinite(a).all() for a in arrays.values())):
                    raise RuntimeError('All finite actual inputs')
                changed += int(np.count_nonzero(im[:, 12] != corrected[:, 12]))
                if len(case['complete_endpoint_receipts']) != 2:
                    raise RuntimeError('Two complete endpoint receipts')
                for e in case['complete_endpoint_receipts']:
                    if not e['all_records_counted_no_truncation'] or e['retained_objects'] > 128 or e['original_builder_eligible'] > e['all_alignment_records']:
                        raise RuntimeError('Untruncated source replay receipt')
                    endpoint_records += e['all_alignment_records']
                batch.append({'index': i, 'image': im, 'corrected': corrected, 'tokens': tok, 'coverage': cov, 'relations': relation['relations'], 'padding': relation['padding_mask'], 'available': av})
                if len(batch) == 4:
                    independently_forward(batch, block, lo)
                    batch.clear()
                    safety()
            if batch:
                independently_forward(batch, block, lo)
            out = {'first_row': lo, 'end_row': hi, 'source_block_SHA256': chunk['NPZ_SHA256'], 'source_case_receipt_SHA256': chunk['receipt_SHA256'], 'all_raw_array_SHA_keys_and_original_geometry_checked': True, 'whole_original_and_both_new_models_independently_forwarded': True, 'all_availability_outside_exact': True, 'probability_max_errors_so_far': dict(errors), 'BAM_residual_arithmetic_independent_second_scan': False}
            jp = F / 'chunks' / (str(num).zfill(5) + '.json')
            with jp.open('x') as f:
                json.dump(out, f, indent=2)
            receipts.append({'first_row': lo, 'end_row': hi, 'path': str(jp), 'SHA256': sha(jp)})
            cursor = hi
            s.update(completed_rows=cursor, completed_chunks=len(receipts), maximum_probability_errors=errors)
            save()
        if next(rows, None) is not None:
            raise RuntimeError('No skipped or extra original rows')
    if cursor != expected or sha(source_path) != source_SHA or formal_ready() != formal:
        raise RuntimeError('Full immutable original group and source audit')
    for path, expected_SHA in source['all_source_files_SHA256'].items():
        if sha(path) != expected_SHA:
            raise RuntimeError('All original input sources immutable through independent audit')
    out = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'all_checks_passed': True, 'group': arg.group, 'row_count': cursor, 'CPU': [arg.cpu], 'GPU_used': False, 'formal_durable_resume_lineage': formal, 'source_probability_run': SCORE_RUN, 'source_probability_result_SHA256': source_SHA, 'all_original_raw_arrays_keys_relations_and_geometry_SHA_verified': True, 'every_original_and_both_new_whole_models_independently_forwarded': True, 'all_availability_outside_exact_original_probabilities': True, 'probability_max_errors': errors, 'changed_quality_tensor_rows': changed, 'source_endpoint_record_count_with_overlap': endpoint_records, 'all_closed_audit_receipts': receipts, 'HG002_read': False, 'truth_read': False, 'new_gradients_or_labels': False, 'model_adopted': False, 'BAM_residual_arithmetic_independent_second_scan': False, 'elapsed_seconds': time.monotonic() - beg, 'limitations': 'Independent every-row raw input/SHA/geometry/complete whole-model probability audit. The sealed corrected quality comes from the prior exact BAM replay; this stage does not independently re-scan BAM arithmetic and is not typed caller/performance validation.'}
    with (F / 'independent_full_scene_probabilities.json').open('x') as f:
        json.dump(out, f, indent=2)
    s.update(status='COMPLETED', stage='complete_full_probability_audit_pending_typed_caller')
    save()
except BaseException as e:
    s.update(status='FAILED', error=str(e))
    save()
    raise
