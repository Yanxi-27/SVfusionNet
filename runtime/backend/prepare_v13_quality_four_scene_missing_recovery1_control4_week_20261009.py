"""All original candidates: exact read replay and complete192-scope probabilities.
No truth, gradient, output geometry changes, support filtering or performance claim.
The typed caller/export/27benchmarks and independent score audit still follow.
"""
import argparse, collections, datetime, hashlib, heapq, json, os, resource, shutil, sys, time, zipfile
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--group', required=True, choices=['wholegenome_10x', 'wholegenome_5x', 'HG00733_native', 'SIM_validation'])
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
RUN = 'quality_pair_scene_probabilities_resume1_missing_recovery1_week_20261009_1'
F = V / 'features' / RUN / arg.group
L = V / 'logs' / RUN / arg.group
if F.exists() or L.exists():
    raise RuntimeError('New protected group only; all partials preserved')
beg = time.monotonic()

def safety():
    if guard_identity is not None:
        control_state()
    if time.monotonic() - beg > 14280 or datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime(2026, 10, 15, 12, 59, tzinfo=datetime.timezone.utc):
        raise RuntimeError('Fixed14280s/week protection')
    if next((int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) < 32 * 1048576 or shutil.disk_usage(V).free < 30 * 2 ** 30:
        raise RuntimeError('Fixed RAM/disk protection')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for z in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(z)
    return h.hexdigest()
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
    if rec['uid'] != os.geteuid() or rec['start_ticks'] != c['guard_start_ticks'] or str(V / 'code/run_v13_quality_scene_missing_recovery1_guard_control4_week_20261009.py') not in rec['cmdline']:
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
safety()
control_state()
sys.path.insert(0, '/home/xlliu/SVFusionNet_code')
sys.path.insert(0, '/home/xlliu/SVFusionNet_code/scripts')
sys.path.insert(0, str(V / 'code'))
import numpy as np, pysam, torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import build_v12_inference_cache as bc
from svfusionnet.data.feature_builder import FeatureBuilder, FeatureConfig, _resolve_reference_chrom
from v13_read_alignment_residual_20261008 import make_residual_feature_builder
from v13_quality_pair_full_input_inference_resume1_control_recovery1_week_20261009 import FullInputQualityPair, ARMS
if sha(V / 'code/v13_quality_pair_full_input_inference_resume1_control_recovery1_week_20261009.py') != 'ed455099f7661fcd12fe188ded3dc2f7120a2efcba9f7230edd019637ad3326a' or sha(V / 'code/v13_read_alignment_residual_20261008.py') != '0c757b0ff6419ff4fa8ea8b48af9e53f29c75c032179ed6b9139e0e927918a35':
    raise RuntimeError('Locked neural/quality scientific source')
from v13_quality_scene_sparse_reuse_terminal_control3_week_20261009 import SOURCE_RUN, SOURCE_WORKER, SOURCE_GUARD, require_failed_exited, sealed_inventory, validate_closed_block
from v13_exact_stream_window_selection_week_20261009 import exact_windows
SOURCE_PINS_REUSE = {'prepare_v13_quality_four_scene_probabilities_resume1_control_recovery1_week_20261009.py': 'ddff213726177dada3c8e573be6670bdd3d03fcf9aa46fe728ad3bb0dcf5e77b', 'run_v13_quality_scene_probabilities_guard_resume1_control_recovery1_week_20261009.py': 'cd4491237b12951f17cf7d975c900644f6f8a218dca5cfe1b182fa02444fb9f6', 'v13_exact_stream_window_selection_week_20261009.py': '1be05539ee582f745b49e0261fa637c75777d5f85ceaf48274dfaa2c0385891a', 'v13_quality_scene_sparse_reuse_terminal_control3_week_20261009.py': 'd596c7fbc8539f23937afca6234cddaf37a564ae41c7f6b326268a4644141459'}
for name, expected_sha in SOURCE_PINS_REUSE.items():
    if sha(V / 'code' / name) != expected_sha:
        raise RuntimeError('Exact original and new execution helper source pins')
source_guard_path = V / 'logs' / (SOURCE_RUN + '_guard') / 'state.json'
source_guard_sha = sha(source_guard_path)
source_guard = json.loads(source_guard_path.read_text())
source_states = {g: json.loads((V / 'logs' / SOURCE_RUN / g / 'state.json').read_text()) for g in ['SIM_validation', 'wholegenome_10x', 'wholegenome_5x', 'HG00733_native']}
actual_commands = []
for p in Path('/proc').iterdir():
    if not p.name.isdigit():
        continue
    try:
        actual_commands.append(p.joinpath('cmdline').read_bytes().decode().split('\x00'))
    except (FileNotFoundError, ProcessLookupError):
        continue
require_failed_exited(source_guard, actual_commands, [str(V / 'code' / SOURCE_WORKER), str(V / 'code' / SOURCE_GUARD)], source_states)
source_state_SHA256 = {g: sha(V / 'logs' / SOURCE_RUN / g / 'state.json') for g in source_states}
pair = FullInputQualityPair(V, 'TRAIN_quality_full_paired_training_20261008_recovery1')
if not L.parent.exists() or not F.parent.exists():
    raise RuntimeError('Protected guard creates new root directories first')
L.mkdir()
F.mkdir()
(F / 'chunks').mkdir()
s = {'pid': os.getpid(), 'status': 'RUNNING', 'group': arg.group, 'CPU': [arg.cpu], 'GPU_used': False, 'HG002_read': False, 'truth_read': False, 'new_gradients_or_labels': False, 'completed_rows': 0, 'completed_chunks': 0, 'fixed_geometry_from_original_trace_only': True, 'typed_support_and_caller_benchmarks_not_in_this_stage': True}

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
input_files = {str(p): sha(p) for p in [manifest, trace, relpath, retain]}
with np.load(trace, allow_pickle=False) as z:
    keys = z['candidate_keys'].copy()
    native = z['probabilities'].copy()
    geometry = {k: z[k].copy() for k in ['bp_bin_logits', 'len_bin_logits', 'bp_residual', 'len_residual']}
    raw_quality = z['relation_quality_input'].copy() if 'relation_quality_input' in z.files else None
if raw_quality is None:
    qp = V / 'features/relation_eventness_probe_20261007_1/call.frozen_relation_outputs.npz'
    input_files[str(qp)] = sha(qp)
    with np.load(qp, allow_pickle=False) as z:
        if not np.array_equal(keys, z['candidate_keys']) or not np.allclose(native, z['base_probabilities'], atol=2e-06, rtol=0):
            raise RuntimeError('Whole native quality source identity')
        raw_quality = z['relation_quality_input'].copy()
with np.load(retain, allow_pickle=False) as z:
    if not np.array_equal(keys, z['candidate_keys']):
        raise RuntimeError('Whole retained six-class source key identity')
    retained = z['probabilities'].copy()
if len(keys) != expected or len(set(keys)) != expected or native.shape != (expected, 6) or (retained.shape != (expected, 6)) or (raw_quality.shape != (expected, 257)):
    raise RuntimeError('All fixed original candidates, no truncation or scoring selection')
if not all((np.isfinite(v).all() for v in [native, retained, raw_quality, *geometry.values()])):
    raise RuntimeError('All original finite trace fields')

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
rels = {k: ZipRows(relpath, k) for k in ['candidate_keys', 'relations', 'padding_mask', 'available']}
cfg = FeatureConfig(window_bp=2048, use_v7=True, max_reads=128, per_read_dim=22, pos_resolution=1024, per_pos_dim=18)
cl, contract = make_residual_feature_builder(FeatureBuilder)
window_cache = collections.OrderedDict()
stream_stats = {'complete_union_records_fetched': 0, 'unique_windows_fetched': 0, 'batches': 0}

def original_endpoint_specs(bam, r):
    cand = bc._candidate_from_dict({**r, 'start': r['candidate_start'], 'end': r['candidate_end'], 'score': r.get('candidate_score', 0.0), 'evidence': r})
    sites = [(cand.chrom, cand.start), (cand.chrom, cand.start)] if cand.svtype_prior == 'INS' else [(cand.chrom, cand.start), (cand.mate_chrom, cand.mate_pos)] if cand.mate_chrom is not None and cand.mate_pos is not None else [(cand.chrom, cand.start), (cand.chrom, cand.end)]
    eps = []
    for site, anchor in sites:
        chrom = _resolve_reference_chrom(bam.references, site)
        length = bam.get_reference_length(chrom)
        lo = max(0, min(anchor - 1024, length - 2048))
        hi = min(length, lo + 2048)
        eps.append({'chrom': chrom, 'anchor': int(anchor), 'start': lo, 'end': hi})
    return eps

def preload_original_endpoints(bam, rows):
    if not 1 <= len(rows) <= 4:
        raise RuntimeError('Bounded original four-case inference batch')
    needed = {}
    for row in rows:
        for slot, ep in enumerate(row['endpoints']):
            key = (bam_path, ep['chrom'], ep['anchor'], ep['start'], ep['end'])
            if key not in window_cache:
                needed[key] = (slot, ep)
    windows = sorted({(ep['chrom'], ep['start'], ep['end']) for slot, ep in needed.values()})
    groups = []
    for w in windows:
        if not groups or groups[-1][0][0] != w[0] or len(groups[-1]) >= 8 or (w[2] - min((x[1] for x in groups[-1])) > 16384):
            groups.append([])
        groups[-1].append(w)
    for group in groups:
        safety()
        chrom = group[0][0]
        selected = exact_windows(bam, chrom, [(w[1], w[2]) for w in group], safety)
        stream_stats['batches'] += 1
        stream_stats['unique_windows_fetched'] += len(group)
        stream_stats['complete_union_records_fetched'] += next(iter(selected.values()))[1]['shared_union_alignment_records']
        for key, (slot, ep) in needed.items():
            cc, lo, hi = (ep['chrom'], ep['start'], ep['end'])
            if (cc, lo, hi) not in group:
                continue
            reads, count = selected[lo, hi]
            old = FeatureBuilder(cfg)
            new = cl(cfg)
            oo = old._build_read_features(bam, cc, lo, hi, anchor=ep['anchor'], slot=slot, window_reads=reads)[:64].copy()
            corr = new._build_read_features(bam, cc, lo, hi, anchor=ep['anchor'], slot=slot, window_reads=reads)[:64].copy()
            receipt = dict(ep, **{k: count[k] for k in ['all_alignment_records', 'original_builder_eligible', 'eligible_query_bases', 'retained_objects', 'all_records_counted_no_truncation']}, shared_union_alignment_records=count['shared_union_alignment_records'], bounded_exact_window_stream_reuse=True)
            window_cache[key] = (oo, corr, receipt)
            if len(window_cache) > 256:
                window_cache.popitem(last=False)
        del selected

def endpoint(bam_path, bam, chrom, anchor, slot):
    length = bam.get_reference_length(chrom)
    lo = max(0, min(anchor - 1024, length - 2048))
    hi = min(length, lo + 2048)
    key = (bam_path, chrom, int(anchor), lo, hi)
    if key not in window_cache:
        raise RuntimeError('Every exact endpoint must have bounded complete stream preloaded')
    oo, corr, receipt = window_cache[key]
    window_cache.move_to_end(key)
    oo = oo.copy()
    corr = corr.copy()
    oo[oo[:, 21] == 1, 20] = slot
    corr[corr[:, 21] == 1, 20] = slot
    return (oo, corr, dict(receipt, bounded_preloaded_exact_window=True))
chunks = []
cursor = changed = 0
max_error = {}
batch = []
staged = []

def forward_batch():
    global changed
    if not batch:
        return
    safety()
    ids = np.asarray([x['index'] for x in batch])
    args = [torch.from_numpy(np.stack([x[k] for x in batch])) for k in ['original_image', 'corrected_image', 'tokens', 'coverage', 'relations', 'padding_mask']]
    av = torch.from_numpy(np.asarray([x['available'] for x in batch], bool))
    p = pair.predict_batch(*args, av, torch.from_numpy(native[ids]), torch.from_numpy(retained[ids]), torch.from_numpy(raw_quality[ids]), independent_full_forward=True)
    for k, v in p['errors'].items():
        max_error[k] = max(max_error.get(k, 0), v)
    for j, x in enumerate(batch):
        x['probabilities'] = {arm: p['probabilities'][arm][j].numpy().copy() for arm in ['retained', *ARMS]}
        x['branch_probabilities'] = {arm: p['raw_branch_probabilities'][arm][j].numpy().copy() for arm in ['retained', *ARMS]}
        x['quality_changed_rows'] = int(np.count_nonzero(x['original_image'][:, 12] != x['corrected_image'][:, 12]))
        changed += x['quality_changed_rows']
        staged.append(x)
    batch.clear()

def load_raw_row(i, line, bam):
    safety()
    r = json.loads(line)
    if i >= expected or r['v13_relation_key'] != str(keys[i]) or int(r['v13_relation_index']) != i or (r['v13_bam'] != bam_path):
        raise RuntimeError('Every original manifest/key/index/BAM identity')
    path = Path(r['npz_path'])
    before = sha(path)
    with np.load(path, allow_pickle=False) as z:
        im = z['image'].copy()
        tok = z['tokens'].copy()
        cov = z['coverage_features'].copy()
    if sha(path) != before:
        raise RuntimeError('Original raw input immutable through read')
    relation = {k: z.row(i) for k, z in rels.items()}
    if str(relation['candidate_keys']) != str(keys[i]):
        raise RuntimeError('Every original relation key')
    cov[5:8] = 0
    if im.shape != (128, 22) or tok.shape != (1024, 18) or cov.shape != (20,) or (relation['relations'].shape != (64, 24)) or (relation['padding_mask'].shape != (64,)):
        raise RuntimeError('Entire original raw input dimensions unchanged')
    return {'index': i, 'key': str(keys[i]), 'path': str(path), 'raw_SHA256': before, 'original_image': im, 'tokens': tok, 'context': cov, 'coverage': cov, 'relations': relation['relations'], 'padding_mask': relation['padding_mask'], 'available': bool(relation['available']), 'endpoints': original_endpoint_specs(bam, r)}

def score_missing_rows(bam, rows):
    preload_original_endpoints(bam, rows)
    for x in rows:
        i = x['index']
        oldparts = []
        newparts = []
        eps = []
        for slot, ep in enumerate(x['endpoints']):
            oo, corr, counts = endpoint(bam_path, bam, ep['chrom'], ep['anchor'], slot)
            oldparts.append(oo)
            newparts.append(corr)
            eps.append(counts)
        rebuilt = np.concatenate(oldparts)
        corr = np.concatenate(newparts)
        im = x['original_image']
        other = [k for k in range(22) if k != 12]
        if not np.array_equal(im, rebuilt) or not np.array_equal(im[:, other], corr[:, other]) or (not np.array_equal(im[im[:, 21] == 0], corr[im[:, 21] == 0])):
            with (L / 'actual_input_mismatch.json').open('x') as h:
                json.dump({'row': i, 'key': x['key'], 'raw_input': x['path'], 'differing_whole_read_entries': int(np.count_nonzero(im != rebuilt)), 'endpoints': eps}, h, indent=2)
            raise RuntimeError('Original whole image/other21/selection/padding must reproduce exactly')
        rec = {'global_row': i, 'key': x['key'], 'raw_NPZ_path': x['path'], 'raw_NPZ_SHA256': x['raw_SHA256'], 'input_arrays_SHA256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in [('original_image', im), ('corrected_image', corr), ('tokens', x['tokens']), ('context', x['coverage']), ('relations', x['relations']), ('padding_mask', x['padding_mask'])]}, 'complete_endpoint_receipts': eps}
        batch.append(dict(x, corrected_image=corr, receipt=rec))
    forward_batch()
source_inventory, unsealed_source_files = sealed_inventory(V / 'features' / SOURCE_RUN / arg.group / 'chunks', expected, safety)
source_group_result = V / 'features' / SOURCE_RUN / arg.group / 'full_scene_quality_probabilities.json'
source_group_SHA = None
if source_group_result.exists():
    source_group_SHA = sha(source_group_result)
    source_complete = json.loads(source_group_result.read_text())
    if source_states[arg.group]['status'] != 'COMPLETED' or not source_complete['all_checks_passed'] or source_complete['row_count'] != expected or (source_complete['formal_durable_resume_lineage'] != pair.formal_lineage) or (source_complete['all_source_files_SHA256'] != input_files) or source_complete['model_adopted']:
        raise RuntimeError('Completed original group source must be wholly immutable and valid')
    listed = {c['first_row'] // 256: (c['NPZ_SHA256'], c['receipt_SHA256']) for c in source_complete['all_sealed_chunks']}
    if listed != {k: (v['NPZ_SHA256'], v['receipt_SHA256']) for k, v in source_inventory.items()}:
        raise RuntimeError('Every original completed group seal exactly accounted for')
reused_rows = 0
missing_rows_scored = 0
reuse_receipts = []
try:
    with manifest.open() as f, pysam.AlignmentFile(bam_path, 'rb', threads=1) as bam:
        seen = 0
        while seen < expected:
            safety()
            wait_permit()
            lo = seen
            hi = min(expected, lo + 256)
            num = lo // 256
            rows = []
            for i in range(lo, hi):
                line = f.readline()
                if not line:
                    raise RuntimeError('Every original manifest row, no truncation')
                rows.append(load_raw_row(i, line, bam))
            p = F / 'chunks' / (str(num).zfill(5) + '.npz')
            jp = p.with_suffix('.json')
            if num in source_inventory:
                info = source_inventory[num]
                proof = validate_closed_block(info, rows, keys, retained, geometry, np, safety)
                os.link(info['path'], p)
                os.link(info['receipt_path'], jp)
                if sha(p) != info['NPZ_SHA256'] or sha(jp) != info['receipt_SHA256']:
                    raise RuntimeError('Every reused hard link exactly matches original seal SHA')
                changed += proof['quality_changed_tensor_rows']
                reused_rows += hi - lo
                for k, v in info['receipt']['probability_max_errors_so_far'].items():
                    max_error[k] = max(max_error.get(k, 0), v)
                reuse_receipts.append(dict(proof, first_row=lo, end_row=hi, source_path=info['path'], source_receipt_path=info['receipt_path']))
            else:
                for start in range(0, len(rows), 4):
                    score_missing_rows(bam, rows[start:start + 4])
                if len(staged) != hi - lo:
                    raise RuntimeError('Every missing original row scored and sealed')
                arrays = {'candidate_keys': keys[lo:hi], 'global_rows': np.arange(lo, hi, dtype=np.int64), 'available': np.asarray([x['available'] for x in staged], bool), 'original_quality': np.stack([x['original_image'][:, 12] for x in staged]), 'corrected_quality': np.stack([x['corrected_image'][:, 12] for x in staged])}
                for arm in ['retained', *ARMS]:
                    arrays[arm] = np.stack([x['probabilities'][arm] for x in staged])
                    arrays[arm + '_raw_branch'] = np.stack([x['branch_probabilities'][arm] for x in staged])
                for k, v in geometry.items():
                    arrays['original_geometry_' + k] = v[lo:hi]
                with p.open('xb') as h:
                    np.savez(h, **arrays)
                receipt = {'first_row': lo, 'end_row': hi, 'NPZ_SHA256': sha(p), 'all_original_raw_read_inputs_bitwise_reproduced': True, 'other21_selection_geometry_padding_unchanged': True, 'all_three_full_six_class_paths_and_actual_new_whole_models_recomputed': True, 'probability_max_errors_so_far': dict(max_error), 'cases': [x['receipt'] for x in staged], 'bounded_exact_window_stream_execution_only': True}
                with jp.open('x') as h:
                    json.dump(receipt, h, indent=2)
                staged.clear()
                missing_rows_scored += hi - lo
            chunks.append({'first_row': lo, 'end_row': hi, 'path': str(p), 'NPZ_SHA256': sha(p), 'receipt_path': str(jp), 'receipt_SHA256': sha(jp)})
            cursor = seen = hi
            s.update(completed_rows=cursor, completed_chunks=len(chunks), quality_changed_tensor_rows=changed, maximum_probability_errors=max_error, reused_source_rows=reused_rows, new_missing_rows_scored=missing_rows_scored, source_sealed_rows_available=sum((v['end_row'] - v['first_row'] for v in source_inventory.values())), missing_only_recovery=True, streaming_execution_counts=stream_stats)
            save()
        if f.readline():
            raise RuntimeError('Original manifest contains unexpected additional rows')
    if cursor != expected or reused_rows + missing_rows_scored != expected or reused_rows != sum((v['end_row'] - v['first_row'] for v in source_inventory.values())) or any((sha(p) != d for p, d in input_files.items())) or (sha(source_guard_path) != source_guard_sha) or any((sha(V / 'logs' / SOURCE_RUN / g / 'state.json') != v for g, v in source_state_SHA256.items())) or (source_group_SHA is not None and sha(source_group_result) != source_group_SHA):
        raise RuntimeError('All original candidates, every sparse seal and source identity immutable')
    for proof in reuse_receipts:
        if sha(proof['source_path']) != proof['source_block_SHA256'] or sha(proof['source_receipt_path']) != proof['source_receipt_SHA256']:
            raise RuntimeError('Every original reused source seal immutable through whole new run')
    out = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'all_checks_passed': True, 'group': arg.group, 'row_count': cursor, 'CPU': [arg.cpu], 'GPU_used': False, 'HG002_read': False, 'truth_read': False, 'new_gradients_or_labels': False, 'formal_durable_resume_lineage': pair.formal_lineage, 'training_result_SHA256': pair.training_SHA256, 'independent_training_audit_SHA256': pair.audit_SHA256, 'actual_final_checkpoint_sources': pair.checkpoints, 'all_source_files_SHA256': input_files, 'all_sealed_chunks': chunks, 'probability_max_errors': max_error, 'all_availability_outside_exact_original_probabilities': True, 'only_existing22D_quality12_input_changed': True, 'all_actual_whole_new_models_forward_checked': True, 'geometry_all_original_trace_only': True, 'typed_support_export_and_caller_benchmarks_complete': False, 'model_adopted': False, 'elapsed_seconds': time.monotonic() - beg, 'source_failed_run': SOURCE_RUN, 'source_guard_SHA256': source_guard_sha, 'source_worker_states_SHA256': source_state_SHA256, 'all_original_sparse_seals_reused_after_full_raw_array_identity_check': True, 'reused_source_rows': reused_rows, 'missing_rows_scored': missing_rows_scored, 'reused_seal_receipts': reuse_receipts, 'unsealed_original_files_preserved': unsealed_source_files, 'stream_execution_counts': stream_stats, 'limitations': 'Missing-only exact full-input execution; every reused raw array/key/SHA verified, without repeated BAM or neural work on sealed rows. Complete independent all-row probability and typed caller audits remain required.'}
    with (F / 'full_scene_quality_probabilities.json').open('x') as h:
        json.dump(out, h, indent=2)
    s.update(status='COMPLETED', stage='full_scores_complete_pending_independent_audit_and_typed_caller')
    save()
except BaseException as e:
    s.update(status='FAILED', error=str(e))
    save()
    raise
