"""Precommitted paired quality-column experiment on all immutable original TRAIN.

Run a disposable full-source random-row IO/gradient budget first, then a separate
four-epoch formal run. No caller adoption or performance claim in this program.
"""
import argparse, collections, copy, datetime, hashlib, json, os, re, resource, shutil, sys, time
from pathlib import Path
os.nice(19)
os.sched_setaffinity(0, {7})
resource.setrlimit(resource.RLIMIT_AS, (8 * 2 ** 30, 8 * 2 ** 30))
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ap = argparse.ArgumentParser()
ap.add_argument('--component-run', required=True)
ap.add_argument('--mode', choices=['budget', 'full'], required=True)
ap.add_argument('--resume-source', required=True)
args = ap.parse_args()
if args.mode != 'full' or args.resume_source != 'TRAIN_quality_full_paired_training_20261008_1':
    raise RuntimeError('Only necessary unfinished steps of exact existing formal pair')
if not re.fullmatch('TRAIN_quality_frozen_full_components_20261008_(1|recovery[0-9]+)', args.component_run):
    raise RuntimeError('Explicit complete own component source')
V = Path('/home/xlliu/SVFusionNet_work/v13')
suffix = args.component_run.split('20261008_')[1]
RUN = 'TRAIN_quality_full_paired_training_20261008_recovery1'
L = V / 'logs' / RUN
F = V / 'features' / RUN
C = V / 'checkpoints' / RUN
if any((p.exists() for p in [L, F, C])):
    raise RuntimeError('New run only; old failures/checkpoints preserved')
for p in [L, F, C]:
    p.mkdir()
beg = time.monotonic()
max_seconds = 14280
state = {'pid': os.getpid(), 'status': 'RUNNING', 'CPU': [7], 'GPU_used': False, 'mode': args.mode, 'formal_training': args.mode == 'full', 'component_run': args.component_run, 'HG002_read': False, 'HG00733_read': False, 'SIM_validation_read': False, 'new_labels': False, 'completed_paired_steps': 0, 'fixed_full_epochs': 4, 'fixed_full_paired_steps': 10436, 'fixed_Q30': True, 'fixed_support2_fraction15_SV50': True, 'only_variable': 'old versus residual read quality column12', 'same_teacher_objective_both_arms': True, 'effective_trainable_core_entries': 192, 'trainable_readout_parameters': 1548}
ARMS = ['legacy_quality_control', 'residual_quality_treatment']
QUALITY_KEY = 'backbone.local_branch.stem_1d.0.weight'

def save():
    p = L / 'state.tmp'
    p.write_text(json.dumps(state, indent=2))
    p.replace(L / 'state.json')

def safety():
    if time.monotonic() - beg > max_seconds or datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime(2026, 10, 15, 12, 59, tzinfo=datetime.timezone.utc):
        raise RuntimeError('Fixed worker/outer deadline protection')
    if next((int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) < 32 * 1048576 or shutil.disk_usage(V).free < 30 * 2 ** 30:
        raise RuntimeError('Fixed RAM/disk protection')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()
save()
try:
    safety()
    prior = {}
    for name in [args.resume_source, 'TRAIN_quality_full_paired_training_guard_20261008_1', 'TRAIN_quality_fixed_followup_chain_week_20261008_recovery1']:
        st = json.loads((V / 'logs' / name / 'state.json').read_text())
        if st['status'] != 'FAILED' or any(((Path('/proc') / str(st[k])).exists() for k in ['pid', 'child_pid'] if st.get(k))):
            raise RuntimeError('Failed old formal worker/guard/chain must actually have exited')
        prior[name] = st
    if prior[args.resume_source].get('error') != 'Fixed worker/outer deadline protection':
        raise RuntimeError('This recovery only handles verified fixed deadline, never input/science failure')
    old_source = V / 'code' / 'train_v13_TRAIN_quality_full_paired_anchor_recovery1_week_20261008.py'
    if sha(old_source) != '089dd3f618447671925c0f99539dacff06d574b195e3b2b75cf3e0ef90b4caaa':
        raise RuntimeError('Original launched training source preserved exactly')
    if (V / 'features' / args.resume_source / 'full_paired_training_result.json').exists():
        raise RuntimeError('Never repeat a completed formal training')
    original_last = prior[args.resume_source]['last_sealed_pair_checkpoint']
    resume_path = Path(original_last['path'])
    if not resume_path.resolve().is_relative_to(V / 'checkpoints' / args.resume_source) or sha(resume_path) != original_last['SHA256']:
        raise RuntimeError('Actual sealed own optimizer checkpoint identity required')
    state.update(resume_source=args.resume_source, last_original_durable_checkpoint=original_last, old_failed_deadline_unchanged=True, unfinished_only=True)
    save()
    audit_name = 'TRAIN_quality_frozen_full_components_integrity_20261008_recovery1'
    audit_state = json.loads((V / 'logs' / audit_name / 'state.json').read_text())
    proof_path = V / 'features' / audit_name / 'independent_full_component_integrity.json'
    proof_SHA = sha(proof_path)
    proof = json.loads(proof_path.read_text())
    if audit_state['status'] != 'COMPLETED' or (Path('/proc') / str(audit_state['pid'])).exists() or (not proof['all_checks_passed']) or (proof['row_count'] != 171645) or (proof['physical_zero_loss_retained'] != 2620) or (proof['all322_independent_full_forward_anchors'] != 322):
        raise RuntimeError('Complete independent full-source cache audit exited first')
    result_path = V / 'features' / args.component_run / 'full_TRAIN_frozen_components.json'
    result_SHA = sha(result_path)
    result = json.loads(result_path.read_text())
    if result_SHA != proof['component_result_SHA256'] or result['row_count'] != 171645 or result['source_overlay_run'] != proof['source_overlay_run']:
        raise RuntimeError('Exact independently audited full source')
    overlay_run = result['source_overlay_run']
    overlay_path = V / 'features' / overlay_run / 'whole_source_quality_overlay.json'
    overlay_SHA = sha(overlay_path)
    overlay = json.loads(overlay_path.read_text())
    if overlay['total_rows'] != 171645 or overlay['all2620_physical_zero_loss_retained'] != 2620 or len(overlay['durable_chunks']) != len(result['all_sealed_chunks']):
        raise RuntimeError('Complete immutable quality source')
    if args.mode == 'full':
        budget_name = 'TRAIN_quality_full_paired_budget_20261008_' + suffix
        bs = json.loads((V / 'logs' / budget_name / 'state.json').read_text())
        budget_path = V / 'features' / budget_name / 'whole_source_paired_budget.json'
        budget = json.loads(budget_path.read_text())
        if bs['status'] != 'COMPLETED' or (Path('/proc') / str(bs['pid'])).exists() or (not budget['all_checks_passed']) or (not budget['temporary_weights_discarded']) or (budget['paired_steps'] != 20) or (budget['component_result_SHA256'] != result_SHA) or (budget['independent_cache_audit_SHA256'] != proof_SHA) or (budget['data_IO_included_10436_steps_projection_seconds'] > 6600):
            raise RuntimeError('Actual disposable full-source IO/gradient budget within fixed7080s first')
    sys.path.insert(0, '/home/xlliu/SVFusionNet_code')
    sys.path.insert(0, str(V / 'code'))
    import numpy as np, torch
    from torch import nn
    from svfusionnet.models import SVFusionNet
    from v13_relation_adapter import V13Core
    from v13_hypothesis_extent_schema import SCHEMA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    baseline_path = V / 'features/readout_only_conditioned_training_20261007_1/TRAIN.frozen_readout_inputs.npz'
    if sha(baseline_path) != proof['original_frozen_TRAIN_SHA256']:
        raise RuntimeError('Original full TRAIN supervision SHA')
    with np.load(baseline_path, allow_pickle=False) as x:
        a = {k: x[k].copy() for k in ['keys', 'labels', 'confidence', 'available', 'sample_ids', 'class_weights', 'legacy_quality', 'legacy_native']}
    if len(a['keys']) != 171645 or len(set(a['keys'])) != 171645 or len(set(a['sample_ids'])) != 9 or (int((a['confidence'][166972:] == 0).sum()) != 2620) or any((any((t in str(x) for t in ['HG002', 'HG00733', 'SIM_validation'])) for x in a['sample_ids'])):
        raise RuntimeError('All original keys/classes/nine sources/zero-loss and exclusions')
    cp = V / 'checkpoints/pilot_full_train_20261007_parallel1/v13_epoch_04.pt'
    hp = V / 'checkpoints/auxiliary_relation_supervision_20261007_1/relation_direct_epoch_08.pt'
    if sha(cp) != proof['checkpoint_SHA256'] or sha(hp) != proof['readout_SHA256']:
        raise RuntimeError('Original immutable core/readout')
    ck = torch.load(cp, map_location='cpu', weights_only=True)
    hc = torch.load(hp, map_location='cpu', weights_only=True)
    base = V13Core(SVFusionNet(**ck['config']['model']), 24, ck['config']['model']['d_model'])
    base.load_state_dict(ck['model_state'], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    mask = torch.zeros_like(base.state_dict()[QUALITY_KEY])
    mask[:, 12, :] = 1
    if tuple(mask.shape) != (64, 22, 3) or int(mask.sum()) != 192:
        raise RuntimeError('Exactly192 existing quality entries; no new layer/dimensions')
    original_head = nn.Linear(257, 6)
    original_head.load_state_dict(hc['readout_state'], strict=True)
    original_head.eval()
    for p in original_head.parameters():
        p.requires_grad_(False)
    models = {arm: copy.deepcopy(base) for arm in ARMS}
    heads = {arm: copy.deepcopy(original_head) for arm in ARMS}
    optimizers = {}
    core_opts = {}
    hooks = []
    for arm in ARMS:
        models[arm].eval()
        heads[arm].eval()
        w = dict(models[arm].named_parameters())[QUALITY_KEY]
        w.requires_grad_(True)
        hooks.append(w.register_hook(lambda g: g * mask))
        for p in heads[arm].parameters():
            p.requires_grad_(True)
        core_opts[arm] = torch.optim.AdamW([w], lr=1e-05, weight_decay=0)
        optimizers[arm] = torch.optim.AdamW(heads[arm].parameters(), lr=0.0001, weight_decay=0.0001)
    y = torch.from_numpy(a['labels'].astype(np.int64))
    conf = torch.from_numpy(a['confidence'])
    available = torch.from_numpy(a['available'])
    cw = torch.from_numpy(a['class_weights'])
    q = torch.from_numpy(a['legacy_quality'])
    old_native = torch.from_numpy(a['legacy_native'])
    with torch.no_grad():
        original_probabilities = torch.softmax(old_native + original_head(q) * available[:, None], 1)
        teacher = ((original_probabilities.argmax(1) == y) & (original_probabilities.max(1).values >= 0.999) & (conf > 0) & available & (y != 5)).clone()
    margin_target = float(np.log(0.999 / 0.001))
    teacher_SHA = hashlib.sha256(teacher.numpy().tobytes()).hexdigest()
    physical = np.asarray([str(x).startswith('SIM_train_physical_') for x in a['sample_ids']])
    pools = [np.flatnonzero((a['labels'] == k) & (a['confidence'] > 0)) for k in range(6)]
    pp = [np.flatnonzero((a['labels'] == k) & (a['confidence'] > 0) & physical) for k in range(6)]
    if any((len(p) == 0 for p in pools)):
        raise RuntimeError('All six original supervised classes retained')
    blocks = result['all_sealed_chunks']
    overlays = overlay['durable_chunks']
    row_block = np.full(171645, -1, np.int32)
    starts = []
    file_handles = collections.OrderedDict()
    small_cache = collections.OrderedDict()
    small_cache_bytes = 0
    small_cache_max_bytes = 2 * 2 ** 30
    small_cache_misses = 0

    def npy_header(f):
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            return np.lib.format.read_array_header_1_0(f)
        if ver == (2, 0):
            return np.lib.format.read_array_header_2_0(f)
        raise RuntimeError('Original numeric NPY version')
    for bi, (block, ob) in enumerate(zip(blocks, overlays)):
        safety()
        lo, hi = (block['first_row'], block['end_row'])
        if lo != (starts[-1][1] if starts else 0) or (lo, hi) != (ob['first_row'], ob['end_row']) or (not 0 < hi - lo <= 256):
            raise RuntimeError('Whole contiguous paired source chunks')
        for path, digest in block['files_SHA256'].items():
            if sha(path) != digest:
                raise RuntimeError('Every immutable independently audited cached file')
        if sha(ob['path']) != ob['NPZ_SHA256'] or sha(ob['receipt_path']) != ob['receipt_SHA256']:
            raise RuntimeError('Every audited full quality overlay SHA')
        row_block[lo:hi] = bi
        starts.append((lo, hi))
    if np.any(row_block < 0) or starts[-1][1] != 171645:
        raise RuntimeError('All171645 rows reachable without truncation')

    def row_array(path, index, shape):
        if path not in file_handles:
            f = Path(path).open('rb')
            dims, order, dtype = npy_header(f)
            if order or dtype != np.float32 or dims[1:] != shape:
                raise RuntimeError('Audited numeric bounded-row-seek cache')
            file_handles[path] = (f, f.tell(), dims[0])
            if len(file_handles) > 32:
                _, old_handle = file_handles.popitem(last=False)
                old_handle[0].close()
        else:
            file_handles.move_to_end(path)
        f, offset, count = file_handles[path]
        if not 0 <= index < count:
            raise RuntimeError('Cache row bounds')
        size = int(np.prod(shape)) * 4
        f.seek(offset + index * size)
        raw = f.read(size)
        if len(raw) != size:
            raise RuntimeError('Untruncated cached row')
        return np.frombuffer(raw, np.float32).copy().reshape(shape)

    def small(bi):
        global small_cache_bytes, small_cache_misses
        if bi in small_cache:
            small_cache.move_to_end(bi)
            return small_cache[bi]
        small_cache_misses += 1
        with np.load(blocks[bi]['components_path'], allow_pickle=False) as x:
            data = {k: x[k].copy() for k in x.files}
        with np.load(overlays[bi]['path'], allow_pickle=False) as x:
            data['corrected_quality'] = x['corrected_quality'].copy()
            overlay_keys = x['keys'].copy()
        lo, hi = starts[bi]
        for k in ['keys', 'labels', 'confidence', 'sample_ids', 'available']:
            if not np.array_equal(data[k], a[k][lo:hi]):
                raise RuntimeError('Every loaded original key/label/conf/source/availability')
        if not np.array_equal(data['normalized_relation_quality'], a['legacy_quality'][lo:hi]):
            raise RuntimeError('Original readout input bitwise retained')
        if not np.array_equal(overlay_keys, a['keys'][lo:hi]) or data['corrected_quality'].shape != (hi - lo, 128) or data['corrected_quality'].dtype != np.float32:
            raise RuntimeError('Every corresponding original corrected-quality key/schema')
        small_cache[bi] = data
        small_cache_bytes += sum((v.nbytes for v in data.values() if isinstance(v, np.ndarray)))
        while small_cache_bytes > small_cache_max_bytes:
            _, removed = small_cache.popitem(last=False)
            small_cache_bytes -= sum((v.nbytes for v in removed.values() if isinstance(v, np.ndarray)))
        if small_cache_bytes > small_cache_max_bytes:
            raise RuntimeError('Bounded immutable small-component cache')
        return data

    def batch(indices):
        old = []
        new = []
        seq = []
        glob = []
        ctx = []
        delta = []
        for i in indices:
            bi = int(row_block[i])
            j = int(i - starts[bi][0])
            block = blocks[bi]
            data = small(bi)
            im = row_array(block['original_image_path'], j, (128, 22))
            corr = im.copy()
            corr[:, 12] = data['corrected_quality'][j]
            old.append(im)
            new.append(corr)
            seq.append(row_array(block['global_sequence_path'], j, (128, 256)))
            glob.append(data['global_feature'][j])
            ctx.append(data['context_feature'][j])
            delta.append(data['delta'][j])
        tensors = {k: torch.from_numpy(np.stack(v)) for k, v in [('original_image', old), ('corrected_image', new), ('sequence', seq), ('global', glob), ('context', ctx), ('delta', delta)]}
        if any((t.device.type != 'cpu' or not torch.isfinite(t).all() for t in tensors.values())):
            raise RuntimeError('Actual complete finite CPU tensors only')
        return tensors

    def logits(arm, image, data, idx):
        b = models[arm].backbone
        local = b.local_branch(image)
        aligned, _ = b.align(local, data['sequence'], token_padding_mask=None)
        evidence = b.evidence_fusion(torch.cat([local, data['global'], aligned], -1))
        gate = torch.softmax(b.channel_gate(torch.cat([evidence, data['context']], -1)), -1)
        z = b.post_fusion(gate[:, 0:1] * evidence + gate[:, 1:2] * data['context'])
        raw = b.heads.fine_classifier(z + models[arm].alpha * data['delta'] * available[idx, None])
        return torch.where(available[idx, None], torch.log_softmax(raw, 1), torch.log_softmax(old_native[idx], 1))

    def frozen_check():
        for arm in ARMS:
            for k, v in models[arm].state_dict().items():
                if k == QUALITY_KEY:
                    if not torch.equal(v[mask == 0], ck['model_state'][k][mask == 0]):
                        raise RuntimeError('Every other21 quality-conv channel bitwise frozen')
                elif not torch.equal(v, ck['model_state'][k]):
                    raise RuntimeError('All other core/native/geometry/alpha/BN tensors bitwise frozen')
    frozen_check()
    exposure = {arm: np.zeros(6, np.float64) for arm in ARMS}
    source_exposure = collections.Counter()
    steps = 0
    times = []
    sampler = hashlib.sha256()
    seals = []
    epoch_mean = []
    state.update(stage='disposable_whole_source_IO_gradient_budget' if args.mode == 'budget' else 'formal_fixed_four_epoch_paired_quality_training', teacher_counts=[int((teacher & (y == k)).sum()) for k in range(6)], teacher_SHA256=teacher_SHA, teacher_Q30_margin=margin_target, all2620_zero_loss_rows_retained=True, full_original_TRAIN_SHA256=proof['original_frozen_TRAIN_SHA256'], source_overlay_run=overlay_run)
    save()
    pair = torch.load(resume_path, map_location='cpu', weights_only=True)
    resume_step = int(pair['paired_steps'])
    if resume_step != original_last['paired_steps'] or not 0 < resume_step < 10436 or pair['component_result_SHA256'] != result_SHA or (pair['source_overlay_result_SHA256'] != overlay_SHA) or (not pair['formal_partial_checkpoint_not_adopted']):
        raise RuntimeError('Exact source and unfinished durable step required')
    prefix_seals = {}
    for source_file in sorted((V / 'checkpoints' / args.resume_source).glob('paired_step_*.pt')):
        step = int(source_file.stem.rsplit('_', 1)[1])
        if step <= resume_step:
            expected_name = f'paired_step_{step:05d}.pt'
            if source_file.name != expected_name:
                raise RuntimeError('Exact old sealed optimizer path')
            prefix_seals[step] = source_file
    prefix_steps = 0
    expected_seal_steps = []
    prefix_map = {}
    for pe in range(1, 5):
        po = torch.randperm(166972, generator=torch.Generator().manual_seed(20261007 + pe))
        pr = np.random.default_rng(20261007 + pe)
        for pf in range(0, 166972, 64):
            safety()
            ps = []
            for slot in range(16):
                cls = int(pr.integers(6))
                pool = pp[cls] if slot % 2 and len(pp[cls]) else pools[cls]
                ps.append(int(pr.choice(pool)))
            pi = torch.cat([po[pf:pf + 64], torch.tensor(ps, dtype=torch.int64)])
            px = pi.numpy()
            sampler.update(px.tobytes())
            pw = conf[pi] * cw[y[pi]]
            source_exposure.update((str(x) for x in a['sample_ids'][px]))
            for k in range(6):
                val = float(pw[y[pi] == k].sum())
                for arm in ARMS:
                    exposure[arm][k] += val
            prefix_steps += 1
            if prefix_steps % 256 == 0 or pf + 64 >= 166972:
                expected_seal_steps.append(prefix_steps)
                prefix_map[prefix_steps] = {'epoch': pe, 'offset': min(pf + 64, 166972), 'rng': json.dumps(pr.bit_generator.state, sort_keys=True), 'sampler': sampler.hexdigest(), 'exposure': exposure[ARMS[0]].copy()}
            if prefix_steps == resume_step:
                break
        if prefix_steps == resume_step:
            break
    if set(prefix_seals) != set(expected_seal_steps) or resume_step not in prefix_map:
        raise RuntimeError('All completed prefix seals retained, no sparse prefix omitted')
    reuse_receipts = []
    for step in expected_seal_steps:
        source_file = prefix_seals[step]
        digest = sha(source_file)
        saved = torch.load(source_file, map_location='cpu', weights_only=True)
        pv = prefix_map[step]
        if saved['paired_steps'] != step or saved['epoch'] != pv['epoch'] or saved['next_original_offset'] != pv['offset'] or (saved['sampler_prefix_SHA256'] != pv['sampler']) or (json.dumps(saved['next_rng_state'], sort_keys=True) != pv['rng']) or (not np.array_equal(saved['exposure'], pv['exposure'])) or (saved['component_result_SHA256'] != result_SHA) or (saved['source_overlay_result_SHA256'] != overlay_SHA):
            raise RuntimeError('Every durable prefix sampler/RNG/exposure/source independently reconstructed')
        for arm in ARMS:
            aw = saved['states'][arm]['quality_weight']
            if not torch.equal(aw[mask == 0], ck['model_state'][QUALITY_KEY][mask == 0]):
                raise RuntimeError('Every old prefix other21 channel bitwise frozen')
            for optname in ['core_optimizer', 'readout_optimizer']:
                for osv in saved['states'][arm][optname]['state'].values():
                    if int(osv['step']) != step:
                        raise RuntimeError('Every old optimizer moment step preserved')
        if step == resume_step and digest != original_last['SHA256']:
            raise RuntimeError('Last advertised seal SHA')
        target = C / source_file.name
        os.link(source_file, target)
        if sha(target) != digest:
            raise RuntimeError('Read-only hardlink exact sealed bytes')
        seals.append({'path': str(target), 'SHA256': digest, 'paired_steps': step})
        reuse_receipts.append({'source': str(source_file), 'path': str(target), 'SHA256': digest, 'paired_steps': step})
    for arm in ARMS:
        with torch.no_grad():
            dict(models[arm].named_parameters())[QUALITY_KEY].copy_(pair['states'][arm]['quality_weight'])
        heads[arm].load_state_dict(pair['states'][arm]['readout_state'], strict=True)
        core_opts[arm].load_state_dict(pair['states'][arm]['core_optimizer'])
        optimizers[arm].load_state_dict(pair['states'][arm]['readout_optimizer'])
        if core_opts[arm].param_groups[0]['lr'] != 1e-05 or core_opts[arm].param_groups[0]['weight_decay'] != 0 or optimizers[arm].param_groups[0]['lr'] != 0.0001 or (optimizers[arm].param_groups[0]['weight_decay'] != 0.0001):
            raise RuntimeError('Original optimizer hyperparameters unchanged')
    frozen_check()
    resume_proof = {'all_checks_passed': True, 'source_run': args.resume_source, 'source_worker_SHA256': sha(old_source), 'source_last_seal': original_last, 'old_recorded_completed_steps': prior[args.resume_source]['completed_paired_steps'], 'durable_resume_step': resume_step, 'last_reported_unsaved_suffix_steps': prior[args.resume_source]['completed_paired_steps'] - resume_step, 'unreported_in_memory_steps_unknown': True, 'no_completed_durable_gradient_repeated': True, 'all_optimizer_moments_restored': True, 'RNG_sampler_exposure_prefix_reconstructed': True, 'all_prefix_seals_read_only_reused': reuse_receipts, 'same_scientific_loss_optimizer_sampling': True, 'IO_change_only_small_immutable_cache_bound_bytes': small_cache_max_bytes, 'address_space_GiB_unchanged': 8, 'no_new_labels': True, 'HG002_read': False}
    resume_proof_path = F / 'durable_resume_preflight.json'
    with resume_proof_path.open('x') as f:
        json.dump(resume_proof, f, indent=2)
    state.update(completed_paired_steps=resume_step, durable_resume_preflight_SHA256=sha(resume_proof_path), resume_durable_steps=resume_step, last_sealed_pair_checkpoint=seals[-1], stage='resume_missing_fixed_four_epoch_steps')
    save()
    steps = resume_step
    replay_cursor = 0
    training_beg = time.monotonic()
    for epoch in range(1, 5):
        order = torch.randperm(166972, generator=torch.Generator().manual_seed(20261007 + epoch))
        rng = np.random.default_rng(20261007 + epoch)
        losses = {arm: [] for arm in ARMS}
        for off in range(0, 166972, 64):
            safety()
            tick = time.monotonic()
            sup = []
            for slot in range(16):
                cls = int(rng.integers(6))
                pool = pp[cls] if slot % 2 and len(pp[cls]) else pools[cls]
                sup.append(int(rng.choice(pool)))
            idx = torch.cat([order[off:off + 64], torch.tensor(sup, dtype=torch.int64)])
            ix = idx.numpy()
            replay_cursor += 1
            if replay_cursor <= resume_step:
                if replay_cursor == resume_step and json.dumps(rng.bit_generator.state, sort_keys=True) != json.dumps(pair['next_rng_state'], sort_keys=True):
                    raise RuntimeError('Exact loop RNG at durable restart boundary')
                continue
            data = batch(ix)
            sampler.update(ix.tobytes())
            weights = conf[idx] * cw[y[idx]]
            source_exposure.update((str(x) for x in a['sample_ids'][ix]))
            for arm, image_key in [(ARMS[0], 'original_image'), (ARMS[1], 'corrected_image')]:
                core_opts[arm].zero_grad(set_to_none=True)
                optimizers[arm].zero_grad(set_to_none=True)
                branch = heads[arm](q[idx]) * available[idx, None]
                combined = logits(arm, data[image_key], data, idx) + branch
                if steps == 0:
                    with torch.no_grad():
                        deployed = torch.softmax(combined, 1)
                        deployed = torch.where(available[idx, None], deployed, original_probabilities[idx])
                        if arm == ARMS[0] and float(abs(deployed - original_probabilities[idx]).max()) > 0.0002:
                            raise RuntimeError('First full-source original control reproduces frozen baseline2e-4')
                        if not torch.equal(deployed[~available[idx]], original_probabilities[idx][~available[idx]]):
                            raise RuntimeError('Exact deployed original probability outside availability')
                per = nn.functional.cross_entropy(combined, y[idx], reduction='none') + 0.5 * nn.functional.cross_entropy(branch, y[idx], reduction='none') * available[idx]
                margin = combined.gather(1, y[idx, None])[:, 0] - torch.logsumexp(combined.masked_fill(nn.functional.one_hot(y[idx], 6).bool(), -float('inf')), 1)
                penalty = torch.relu(margin_target - margin).square() * teacher[idx]
                loss = ((per + penalty) * weights).sum() / weights.sum().clamp_min(1e-08)
                if not torch.isfinite(loss) or not torch.isfinite(penalty).all() or torch.any(penalty[~teacher[idx]] != 0):
                    raise RuntimeError('Finite identical full-source CE/auxiliary/positive margin scope')
                loss.backward()
                w = dict(models[arm].named_parameters())[QUALITY_KEY]
                if w.grad is None or not torch.isfinite(w.grad).all() or torch.count_nonzero(w.grad[mask == 0]) or any((p.grad is not None for k, p in models[arm].named_parameters() if k != QUALITY_KEY)):
                    raise RuntimeError('Exactly192 effective core gradients; all other parameters frozen')
                nn.utils.clip_grad_norm_([w], 1)
                nn.utils.clip_grad_norm_(heads[arm].parameters(), 1)
                core_opts[arm].step()
                optimizers[arm].step()
                losses[arm].append(float(loss.detach()))
                for k in range(6):
                    exposure[arm][k] += float(weights[y[idx] == k].sum())
            steps += 1
            times.append(time.monotonic() - tick)
            if steps % 128 == 0 or args.mode == 'budget':
                frozen_check()
                state.update(completed_paired_steps=steps, epoch=epoch, immutable_small_cache_bytes=small_cache_bytes, immutable_small_cache_blocks=len(small_cache), immutable_small_cache_misses=small_cache_misses)
                save()
            if args.mode == 'full' and (steps % 256 == 0 or off + 64 >= 166972):
                frozen_check()
                resume = {'paired_steps': steps, 'epoch': epoch, 'next_original_offset': min(off + 64, 166972), 'next_rng_state': rng.bit_generator.state, 'sampler_prefix_SHA256': sampler.hexdigest(), 'exposure': exposure[ARMS[0]].tolist(), 'component_result_SHA256': result_SHA, 'source_overlay_result_SHA256': overlay_SHA, 'states': {arm: {'quality_weight': models[arm].state_dict()[QUALITY_KEY].clone(), 'readout_state': heads[arm].state_dict(), 'core_optimizer': core_opts[arm].state_dict(), 'readout_optimizer': optimizers[arm].state_dict()} for arm in ARMS}, 'formal_partial_checkpoint_not_adopted': True}
                path = C / f'paired_step_{steps:05d}.pt'
                with path.open('xb') as f:
                    torch.save(resume, f)
                seals.append({'path': str(path), 'SHA256': sha(path), 'paired_steps': steps})
                state.update(completed_paired_steps=steps, last_sealed_pair_checkpoint=seals[-1])
                save()
            if args.mode == 'budget' and steps == 20:
                break
        epoch_mean.append({'epoch': epoch, 'resumed_suffix_loss_only': True, 'prefix_loss_unavailable_not_invented': True, 'loss': {arm: float(np.mean(v)) if v else None for arm, v in losses.items()}})
        if args.mode == 'budget':
            break
    if not np.array_equal(exposure[ARMS[0]], exposure[ARMS[1]]) or np.any(exposure[ARMS[0]] <= 0):
        raise RuntimeError('Actual identical six-class weighted exposure')
    frozen_check()
    changes = {}
    for arm in ARMS:
        w = models[arm].state_dict()[QUALITY_KEY]
        changes[arm] = {'quality_entries': int(torch.count_nonzero(w[mask.bool()] - ck['model_state'][QUALITY_KEY][mask.bool()])), 'readout_entries': sum((int(torch.count_nonzero(v - hc['readout_state'][k])) for k, v in heads[arm].state_dict().items()))}
        if min(changes[arm].values()) <= 0:
            raise RuntimeError('Both original192-channel/readout arms actually updated')
    if sha(result_path) != result_SHA or sha(proof_path) != proof_SHA or sha(overlay_path) != overlay_SHA or (sha(cp) != proof['checkpoint_SHA256']) or (sha(hp) != proof['readout_SHA256']) or (sha(baseline_path) != proof['original_frozen_TRAIN_SHA256']):
        raise RuntimeError('Original source, audits and checkpoints immutable')
    common = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'all_checks_passed': True, 'CPU': [7], 'GPU_used': False, 'row_count': 171645, 'physical_zero_loss_retained': 2620, 'source_counts': proof['source_counts'], 'paired_steps': steps, 'component_run': args.component_run, 'component_result_SHA256': result_SHA, 'independent_cache_audit_SHA256': proof_SHA, 'source_overlay_run': overlay_run, 'source_overlay_result_SHA256': overlay_SHA, 'original_frozen_TRAIN_SHA256': proof['original_frozen_TRAIN_SHA256'], 'checkpoint_SHA256': proof['checkpoint_SHA256'], 'readout_SHA256': proof['readout_SHA256'], 'teacher_SHA256': teacher_SHA, 'teacher_counts': state['teacher_counts'], 'same_TRAIN_Q30_margin_squared_hinge_strength_both_arms': 1, 'effective_core_entries': 192, 'readout_parameter_count': 1548, 'all_other_core_channels_parameters_and_BN_bitwise_frozen': True, 'only_between_arm_variable': 'original versus residual quality column12', 'per_arm_identical_class_weighted_exposure': exposure[ARMS[0]].tolist(), 'source_exposure_same_indices_both_arms': dict(source_exposure), 'sampler_SHA256': sampler.hexdigest(), 'actual_parameter_changes': changes, 'fixed_geometry_and_candidate_trace_preserved_for_future_evaluation': True, 'all_availability_outside_original_probability_preservation_required': True, 'new_labels': False, 'HG002_read': False, 'HG00733_read': False, 'SIM_validation_read': False, 'elapsed_seconds': time.monotonic() - beg, 'paired_training_with_data_IO_seconds': time.monotonic() - training_beg, 'history': epoch_mean, 'peak_RSS_GiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 'caller_performance_or_model_adoption': False}
    if args.mode == 'budget':
        if steps != 20:
            raise RuntimeError('Exactly20 whole-source disposable paired batches')
        for h in hooks:
            h.remove()
        del models, heads, optimizers, core_opts
        projection = float(np.mean(times)) * 10436
        output = {**common, 'temporary_weights_discarded': True, 'no_formal_checkpoint': True, 'actual_step_seconds': times, 'data_IO_included_10436_steps_projection_seconds': projection, 'projection_within_fixed7080s_budget': projection <= 6600, 'limitations': 'Disposable20 full-source random-row batches include bounded seek IO; no performance evidence or guaranteed wall-time upper bound. Formal training still requires full authority and its protected stage.'}
        with (F / 'whole_source_paired_budget.json').open('x') as f:
            json.dump(output, f, indent=2)
    else:
        if steps != 10436 or set(source_exposure) != set((str(x) for x in a['sample_ids'])):
            raise RuntimeError('Four full epochs10436 identical updates and all nine source exposures')
        checkpoints = {}
        for arm in ARMS:
            path = C / (arm + '.epoch04.pt')
            payload = {'model_state': models[arm].state_dict(), 'config': ck['config'], 'relation_readout_state': heads[arm].state_dict(), 'mu': hc['mu'], 'sd': hc['sd'], 'epochs': 4, 'equal_updates': 10436, 'arm': arm, 'candidate_extent_schema': SCHEMA, 'quality_scope': 'existing22D_column12_only192_weights', 'quality_formula': 'legacy_NM_reference_span' if arm == ARMS[0] else 'v13_read_alignment_residual_v1', 'read_quality_column': 12, 'effective_core_trainable_entries': 192, 'only_core_trainable_parameter': QUALITY_KEY, 'all_other_core_native_geometry_alpha_BN_bitwise_frozen': True, 'native_classifier_updated': False, 'fixed_geometry_trace_must_be_original': True, 'deployment_gate': 'all_relation_available_outside_exact_original_probabilities', 'no_new_labels': True, 'HG002_used': False, 'validation_used_for_gradient': False, 'same_TRAIN_Q30_margin_squared_hinge_strength': 1, 'teacher_SHA256': teacher_SHA, 'original_checkpoint_SHA256': proof['checkpoint_SHA256'], 'original_readout_SHA256': proof['readout_SHA256'], 'full_original_TRAIN_SHA256': proof['original_frozen_TRAIN_SHA256'], 'full_cache_result_SHA256': result_SHA}
            with path.open('xb') as f:
                torch.save(payload, f)
            checkpoints[arm] = {'path': str(path), 'SHA256': sha(path)}
        output = {**common, 'formal_four_epoch_checkpoints': checkpoints, 'sealed_pair_resume_checkpoints': seals, 'durable_resume_preflight_path': str(resume_proof_path), 'durable_resume_preflight_SHA256': sha(resume_proof_path), 'resumed_from_durable_steps': resume_step, 'source_failed_run': args.resume_source, 'limitations': 'Formal paired TRAIN result only. Must independently audit training/source/frozen scope and complete all four scenes27benchmarks and typed support before any adoption; no HG002 read.'}
        with (F / 'full_paired_training_result.json').open('x') as f:
            json.dump(output, f, indent=2)
    state.update(status='COMPLETED', stage='whole_source_disposable_budget_weights_discarded' if args.mode == 'budget' else 'formal_four_epoch_pair_complete_pending_independent_audit_and_full_scenes', completed_paired_steps=steps)
    save()
    print(json.dumps({k: v for k, v in output.items() if k not in ['actual_step_seconds', 'sealed_pair_resume_checkpoints']}))
except BaseException as e:
    state.update(status='FAILED', error=str(e))
    save()
    raise
