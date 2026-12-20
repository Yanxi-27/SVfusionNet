"""Independent paired TRAIN scope, sampler, teacher and saved-layer audit.

No new gradients. All TRAIN diagnostic counts remain internal candidate-row
counts; this program neither benchmarks a caller nor adopts a checkpoint.
"""
import argparse, collections, datetime, hashlib, json, os, re, resource, shutil, sys, time
from pathlib import Path
os.nice(19)
os.sched_setaffinity(0, {7})
resource.setrlimit(resource.RLIMIT_AS, (8 * 2 ** 30, 8 * 2 ** 30))
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ap = argparse.ArgumentParser()
ap.add_argument('--training-run', required=True)
arg = ap.parse_args()
if not re.fullmatch('TRAIN_quality_full_paired_training_20261008_(1|recovery[0-9]+)', arg.training_run):
    raise RuntimeError('Explicit complete own paired TRAIN run')
V = Path('/home/xlliu/SVFusionNet_work/v13')
suffix = arg.training_run.split('20261008_')[1]
RUN = 'TRAIN_quality_full_paired_training_integrity_20261008_' + suffix
L = V / 'logs' / RUN
F = V / 'features' / RUN
if L.exists() or F.exists():
    raise RuntimeError('New independent audit only; preserve all completed/failed outputs')
L.mkdir()
F.mkdir()
(F / 'chunks').mkdir()
beg = time.monotonic()
state = {'pid': os.getpid(), 'status': 'RUNNING', 'CPU': [7], 'GPU_used': False, 'training_run': arg.training_run, 'completed_rows': 0, 'new_gradients_or_labels': False, 'HG002_read': False, 'HG00733_read': False, 'SIM_validation_read': False}
ARMS = ['legacy_quality_control', 'residual_quality_treatment']
KEY = 'backbone.local_branch.stem_1d.0.weight'

def save():
    p = L / 'state.tmp'
    p.write_text(json.dumps(state, indent=2))
    p.replace(L / 'state.json')

def safety():
    if time.monotonic() - beg > 1700 or datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime(2026, 10, 15, 12, 59, tzinfo=datetime.timezone.utc):
        raise RuntimeError('Fixed1700s/outer human authority')
    if next((int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))) < 32 * 1048576 or shutil.disk_usage(V).free < 30 * 2 ** 30:
        raise RuntimeError('Fixed RAM/disk protection')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(block)
    return h.hexdigest()
save()
try:
    safety()
    for name in [arg.training_run, 'TRAIN_quality_full_paired_training_guard_20261008_' + suffix]:
        st = json.loads((V / 'logs' / name / 'state.json').read_text())
        if st['status'] != 'COMPLETED' or any(((Path('/proc') / str(st[k])).exists() for k in ['pid', 'child_pid'] if st.get(k))):
            raise RuntimeError('Formal worker and guard actually completed and exited first')
    result_path = V / 'features' / arg.training_run / 'full_paired_training_result.json'
    result_SHA = sha(result_path)
    result = json.loads(result_path.read_text())
    if not result['all_checks_passed'] or result['paired_steps'] != 10436 or result['row_count'] != 171645 or (result['physical_zero_loss_retained'] != 2620) or result['new_labels'] or result['caller_performance_or_model_adoption']:
        raise RuntimeError('Complete unadopted four-epoch TRAIN evidence')
    worker = V / 'code/train_v13_TRAIN_quality_full_paired_durable_resume_recovery2_week_20261009.py'
    if sha(worker) != 'c4af6b8b4d9a3b4c123ee7b1d3efee826ac42986765ffa52af198f8630266eb7':
        raise RuntimeError('Actual exact precommitted training source SHA')
    if arg.training_run != 'TRAIN_quality_full_paired_training_20261008_recovery1':
        raise RuntimeError('Exact completed durable-resume run')
    rp = Path(result['durable_resume_preflight_path'])
    if not rp.resolve().is_relative_to(V / 'features' / arg.training_run) or sha(rp) != result['durable_resume_preflight_SHA256']:
        raise RuntimeError('Independent resume lineage receipt SHA')
    resume = json.loads(rp.read_text())
    old = json.loads((V / 'logs' / 'TRAIN_quality_full_paired_training_20261008_1' / 'state.json').read_text())
    if not resume['all_checks_passed'] or resume['durable_resume_step'] != 2816 or result['resumed_from_durable_steps'] != 2816 or (resume['source_last_seal'] != old['last_sealed_pair_checkpoint']) or (old['status'] != 'FAILED') or (Path('/proc') / str(old['pid'])).exists() or (not resume['all_optimizer_moments_restored']) or (not resume['RNG_sampler_exposure_prefix_reconstructed']):
        raise RuntimeError('Old failed source, durable2816 and exact optimizer/RNG identity')
    if sha(V / 'code' / 'train_v13_TRAIN_quality_full_paired_anchor_recovery1_week_20261008.py') != resume['source_worker_SHA256']:
        raise RuntimeError('Preserve old original training source SHA')
    for receipt in resume['all_prefix_seals_read_only_reused']:
        if sha(receipt['source']) != receipt['SHA256'] or sha(receipt['path']) != receipt['SHA256']:
            raise RuntimeError('Each old/new durable prefix seal identical before full independent audit')
    component_run = result['component_run']
    component_path = V / 'features' / component_run / 'full_TRAIN_frozen_components.json'
    if sha(component_path) != result['component_result_SHA256']:
        raise RuntimeError('Exact full component source SHA')
    component = json.loads(component_path.read_text())
    cache_proof_path = V / 'features' / 'TRAIN_quality_frozen_full_components_integrity_20261008_recovery1' / 'independent_full_component_integrity.json'
    if sha(cache_proof_path) != result['independent_cache_audit_SHA256']:
        raise RuntimeError('Independent full cache audit SHA')
    cache_proof = json.loads(cache_proof_path.read_text())
    if not cache_proof['all_checks_passed'] or cache_proof['row_count'] != 171645 or cache_proof['all322_independent_full_forward_anchors'] != 322 or (cache_proof['component_result_SHA256'] != result['component_result_SHA256']):
        raise RuntimeError('Whole independently audited original inputs')
    overlay_path = V / 'features' / result['source_overlay_run'] / 'whole_source_quality_overlay.json'
    if sha(overlay_path) != result['source_overlay_result_SHA256']:
        raise RuntimeError('All-source old/residual quality lineage SHA')
    overlay = json.loads(overlay_path.read_text())
    if overlay['total_rows'] != 171645 or overlay['all2620_physical_zero_loss_retained'] != 2620 or len(overlay['durable_chunks']) != len(component['all_sealed_chunks']):
        raise RuntimeError('Complete unchanged full source quality overlay')
    baseline_path = V / 'features/readout_only_conditioned_training_20261007_1/TRAIN.frozen_readout_inputs.npz'
    if sha(baseline_path) != result['original_frozen_TRAIN_SHA256'] or result['original_frozen_TRAIN_SHA256'] != cache_proof['original_frozen_TRAIN_SHA256']:
        raise RuntimeError('Original full supervision SHA')
    sys.path.insert(0, '/home/xlliu/SVFusionNet_code')
    sys.path.insert(0, str(V / 'code'))
    import numpy as np, torch
    from svfusionnet.models import SVFusionNet
    from v13_relation_adapter import V13Core
    from v13_hypothesis_extent_schema import SCHEMA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(baseline_path, allow_pickle=False) as x:
        a = {k: x[k].copy() for k in ['keys', 'labels', 'confidence', 'available', 'sample_ids', 'class_weights', 'legacy_quality', 'legacy_native']}
    if len(a['keys']) != 171645 or len(set(a['keys'])) != 171645 or len(set(a['sample_ids'])) != 9 or (int((a['confidence'][166972:] == 0).sum()) != 2620) or any((any((t in str(x) for t in ['HG002', 'HG00733', 'SIM_validation'])) for x in a['sample_ids'])):
        raise RuntimeError('All original TRAIN rows/9 processing sources/2620zero/exclusion')
    cp = V / 'checkpoints/pilot_full_train_20261007_parallel1/v13_epoch_04.pt'
    hp = V / 'checkpoints/auxiliary_relation_supervision_20261007_1/relation_direct_epoch_08.pt'
    if sha(cp) != result['checkpoint_SHA256'] or sha(hp) != result['readout_SHA256'] or result['checkpoint_SHA256'] != 'da12b18a2605fe3f833f8b51633a1ea592ce2ca244dce28473652503624c704a' or (result['readout_SHA256'] != '39177d512fdd9dd1125b8dcada255437d4563a0ced59a6d8f30e87d381a784f3'):
        raise RuntimeError('Original core and readout fixed SHA')
    ck = torch.load(cp, map_location='cpu', weights_only=True)
    hc = torch.load(hp, map_location='cpu', weights_only=True)
    oldhead = torch.nn.Linear(257, 6)
    oldhead.load_state_dict(hc['readout_state'], strict=True)
    oldhead.eval()
    for p in oldhead.parameters():
        p.requires_grad_(False)
    y = torch.from_numpy(a['labels'].astype(np.int64))
    conf = torch.from_numpy(a['confidence'])
    cw = torch.from_numpy(a['class_weights'])
    av = torch.from_numpy(a['available'])
    q = torch.from_numpy(a['legacy_quality'])
    oldnative = torch.from_numpy(a['legacy_native'])
    with torch.no_grad():
        original = torch.softmax(oldnative + oldhead(q) * av[:, None], 1)
        teacher = ((original.argmax(1) == y) & (original.max(1).values >= 0.999) & (conf > 0) & av & (y != 5)).clone()
    if hashlib.sha256(teacher.numpy().tobytes()).hexdigest() != result['teacher_SHA256'] or [int((teacher & (y == k)).sum()) for k in range(6)] != result['teacher_counts'] or torch.any(teacher[a['confidence'] == 0]) or torch.any(teacher[y == 5]):
        raise RuntimeError('Independently recomputed full TRAIN-only valid Q30-positive teacher')
    physical = np.asarray([str(s).startswith('SIM_train_physical_') for s in a['sample_ids']])
    pools = [np.flatnonzero((a['labels'] == k) & (a['confidence'] > 0)) for k in range(6)]
    pp = [np.flatnonzero((a['labels'] == k) & (a['confidence'] > 0) & physical) for k in range(6)]
    sampling = hashlib.sha256()
    exposure = np.zeros(6, np.float64)
    sources = collections.Counter()
    steps = 0
    expected_seals = []
    seal_prefixes = {}
    for epoch in range(1, 5):
        order = torch.randperm(166972, generator=torch.Generator().manual_seed(20261007 + epoch))
        rng = np.random.default_rng(20261007 + epoch)
        for off in range(0, 166972, 64):
            if off % 8192 == 0:
                safety()
            supplemental = []
            for slot in range(16):
                cls = int(rng.integers(6))
                pool = pp[cls] if slot % 2 and len(pp[cls]) else pools[cls]
                supplemental.append(int(rng.choice(pool)))
            idx = torch.cat([order[off:off + 64], torch.tensor(supplemental, dtype=torch.int64)])
            ix = idx.numpy()
            sampling.update(ix.tobytes())
            w = conf[idx] * cw[y[idx]]
            sources.update((str(s) for s in a['sample_ids'][ix]))
            for k in range(6):
                exposure[k] += float(w[y[idx] == k].sum())
            steps += 1
            if steps % 256 == 0 or off + 64 >= 166972:
                expected_seals.append(steps)
                seal_prefixes[steps] = {'sampler': sampling.hexdigest(), 'exposure': exposure.copy(), 'epoch': epoch, 'next_original_offset': min(off + 64, 166972), 'rng': json.dumps(rng.bit_generator.state, sort_keys=True)}
    if steps != 10436 or sampling.hexdigest() != result['sampler_SHA256'] or (not np.array_equal(exposure, np.asarray(result['per_arm_identical_class_weighted_exposure']))) or (dict(sources) != result['source_exposure_same_indices_both_arms']) or ([s['paired_steps'] for s in result['sealed_pair_resume_checkpoints']] != expected_seals):
        raise RuntimeError('Whole fixed sampler/64+16/physical source/class/confidence exposure and all sealed steps')
    models = {}
    heads = {}
    final = {}
    mask = torch.zeros_like(ck['model_state'][KEY], dtype=torch.bool)
    mask[:, 12, :] = True
    if tuple(mask.shape) != (64, 22, 3) or int(mask.sum()) != 192:
        raise RuntimeError('Exactly192 existing quality entries')
    for arm in ARMS:
        saved = result['formal_four_epoch_checkpoints'][arm]
        path = Path(saved['path'])
        if not path.resolve().is_relative_to(V / 'checkpoints' / arg.training_run) or sha(path) != saved['SHA256']:
            raise RuntimeError('Complete own final checkpoint SHA')
        c = torch.load(path, map_location='cpu', weights_only=True)
        final[arm] = c
        if c['arm'] != arm or c['epochs'] != 4 or c['equal_updates'] != 10436 or (c['config']['model'] != ck['config']['model']) or (c['candidate_extent_schema'] != SCHEMA) or (c['quality_scope'] != 'existing22D_column12_only192_weights') or (c['effective_core_trainable_entries'] != 192) or (c['only_core_trainable_parameter'] != KEY) or c['native_classifier_updated'] or (c['quality_formula'] != ('legacy_NM_reference_span' if arm == ARMS[0] else 'v13_read_alignment_residual_v1')) or (not c['fixed_geometry_trace_must_be_original']) or (c['deployment_gate'] != 'all_relation_available_outside_exact_original_probabilities') or (c['teacher_SHA256'] != result['teacher_SHA256']) or (c['same_TRAIN_Q30_margin_squared_hinge_strength'] != 1) or c['HG002_used'] or c['validation_used_for_gradient'] or (not c['no_new_labels']) or (not torch.equal(c['mu'], hc['mu'])) or (not torch.equal(c['sd'], hc['sd'])):
            raise RuntimeError('Actual unchanged architecture, formula and precommitted supervision/deployment contract')
        if set(c['model_state']) != set(ck['model_state']) or set(c['relation_readout_state']) != set(hc['readout_state']):
            raise RuntimeError('Complete original model/readout state structure')
        for k, v in c['model_state'].items():
            if v.shape != ck['model_state'][k].shape or v.dtype != ck['model_state'][k].dtype or v.device.type != 'cpu' or (not torch.isfinite(v).all()):
                raise RuntimeError('Actual finite CPU original core tensor schema')
            if k == KEY:
                if not torch.equal(v[~mask], ck['model_state'][k][~mask]):
                    raise RuntimeError('Every other21 stem channel bitwise frozen')
            elif not torch.equal(v, ck['model_state'][k]):
                raise RuntimeError('Every native classifier/encoder/relation/geometry/alpha/BN tensor bitwise frozen')
        quality_changes = int(torch.count_nonzero(c['model_state'][KEY][mask] - ck['model_state'][KEY][mask]))
        readout_changes = sum((int(torch.count_nonzero(v - hc['readout_state'][k])) for k, v in c['relation_readout_state'].items()))
        if min(quality_changes, readout_changes) <= 0 or result['actual_parameter_changes'][arm] != {'quality_entries': quality_changes, 'readout_entries': readout_changes}:
            raise RuntimeError('Actual192-channel and readout updates in both arms')
        model = V13Core(SVFusionNet(**ck['config']['model']), 24, ck['config']['model']['d_model'])
        model.load_state_dict(c['model_state'], strict=True)
        model.eval()
        head = torch.nn.Linear(257, 6)
        head.load_state_dict(c['relation_readout_state'], strict=True)
        head.eval()
        for module in [model, head]:
            for p in module.parameters():
                p.requires_grad_(False)
        models[arm] = model
        heads[arm] = head
    for sealed in result['sealed_pair_resume_checkpoints']:
        safety()
        path = Path(sealed['path'])
        if not path.resolve().is_relative_to(V / 'checkpoints' / arg.training_run) or sha(path) != sealed['SHA256']:
            raise RuntimeError('Every sealed pair path and SHA')
        pair = torch.load(path, map_location='cpu', weights_only=True)
        step = sealed['paired_steps']
        prefix = seal_prefixes[step]
        if pair['paired_steps'] != step or pair['epoch'] != prefix['epoch'] or pair['next_original_offset'] != prefix['next_original_offset'] or (pair['sampler_prefix_SHA256'] != prefix['sampler']) or (not np.array_equal(pair['exposure'], prefix['exposure'])) or (json.dumps(pair['next_rng_state'], sort_keys=True) != prefix['rng']) or (pair['component_result_SHA256'] != result['component_result_SHA256']) or (pair['source_overlay_result_SHA256'] != result['source_overlay_result_SHA256']):
            raise RuntimeError('All paired checkpoint sampler/exposure/source identities')
        for arm in ARMS:
            part = pair['states'][arm]
            weight = part['quality_weight']
            if weight.shape != mask.shape or not torch.equal(weight[~mask], ck['model_state'][KEY][~mask]) or (not torch.isfinite(weight).all()):
                raise RuntimeError('All intermediate other21 quality channels frozen')
            for opt_name, lr, wd, counts in [('core_optimizer', 1e-05, 0, 1), ('readout_optimizer', 0.0001, 0.0001, 2)]:
                opt = part[opt_name]
                if len(opt['param_groups']) != 1 or opt['param_groups'][0]['lr'] != lr or opt['param_groups'][0]['weight_decay'] != wd or (len(opt['param_groups'][0]['params']) != counts) or (len(opt['state']) != counts):
                    raise RuntimeError('Fixed same effective optimizer budgets')
                for values in opt['state'].values():
                    if int(values['step']) != step or not torch.isfinite(values['exp_avg']).all() or (not torch.isfinite(values['exp_avg_sq']).all()):
                        raise RuntimeError('Finite actual optimizer moment/step identities')
                    if opt_name == 'core_optimizer' and (values['exp_avg'].shape != mask.shape or torch.count_nonzero(values['exp_avg'][~mask]) or torch.count_nonzero(values['exp_avg_sq'][~mask])):
                        raise RuntimeError('No hidden moment/update outside192 quality weights')
            if step == 10436 and (not torch.equal(weight, final[arm]['model_state'][KEY]) or any((not torch.equal(v, final[arm]['relation_readout_state'][k]) for k, v in part['readout_state'].items()))):
                raise RuntimeError('Final complete checkpoints equal last durable paired state')
    probabilities = {arm: np.empty((171645, 6), np.float32) for arm in ARMS}
    cursor = 0
    receipts = []
    state['stage'] = 'independent_all171645_post_training_saved_layer_probabilities'
    save()
    for block, ob in zip(component['all_sealed_chunks'], overlay['durable_chunks']):
        safety()
        lo, hi = (block['first_row'], block['end_row'])
        n = hi - lo
        if lo != cursor or (lo, hi) != (ob['first_row'], ob['end_row']) or (not 0 < n <= 256) or (sha(block['receipt_path']) != block['receipt_SHA256']):
            raise RuntimeError('Whole full-cache/quality row alignment')
        for path, digest in block['files_SHA256'].items():
            if sha(path) != digest:
                raise RuntimeError('Immutable whole cached arrays')
        if sha(ob['path']) != ob['NPZ_SHA256']:
            raise RuntimeError('Every immutable corrected-quality array')
        sequence = np.load(block['global_sequence_path'], allow_pickle=False)
        image = np.load(block['original_image_path'], allow_pickle=False)
        with np.load(block['components_path'], allow_pickle=False) as x:
            data = {k: x[k].copy() for k in x.files}
        with np.load(ob['path'], allow_pickle=False) as x:
            quality = x['corrected_quality'].copy()
            quality_keys = x['keys'].copy()
        for k in ['keys', 'labels', 'confidence', 'available', 'sample_ids']:
            if not np.array_equal(data[k], a[k][lo:hi]):
                raise RuntimeError('All original labels/confidence/source/keys/availability retained')
        if sequence.shape != (n, 128, 256) or image.shape != (n, 128, 22) or quality.shape != (n, 128) or (not np.array_equal(data['normalized_relation_quality'], a['legacy_quality'][lo:hi])) or (not np.array_equal(quality_keys, a['keys'][lo:hi])):
            raise RuntimeError('Original layer/cache/input dimensions and unchanged normalized relation inputs')
        corrected = image.copy()
        corrected[:, :, 12] = quality
        with torch.inference_mode():
            for arm, images in [(ARMS[0], image), (ARMS[1], corrected)]:
                for start in range(0, n, 16):
                    safety()
                    end = min(n, start + 16)
                    idx = slice(lo + start, lo + end)
                    b = models[arm].backbone
                    im = torch.from_numpy(images[start:end])
                    seq = torch.from_numpy(sequence[start:end])
                    glob = torch.from_numpy(data['global_feature'][start:end])
                    ctx = torch.from_numpy(data['context_feature'][start:end])
                    delta = torch.from_numpy(data['delta'][start:end])
                    active = av[idx, None]
                    if any((t.device.type != 'cpu' for t in [im, seq, glob, ctx, delta, active])):
                        raise RuntimeError('Actual CPU-only independent forward')
                    local = b.local_branch(im)
                    aligned, _ = b.align(local, seq, token_padding_mask=None)
                    evidence = b.evidence_fusion(torch.cat([local, glob, aligned], -1))
                    gate = torch.softmax(b.channel_gate(torch.cat([evidence, ctx], -1)), -1)
                    z = b.post_fusion(gate[:, 0:1] * evidence + gate[:, 1:2] * ctx)
                    native = b.heads.fine_classifier(z + models[arm].alpha * delta * active)
                    deployed = torch.softmax(torch.log_softmax(native, 1) + heads[arm](q[idx]) * active, 1)
                    deployed = torch.where(active, deployed, original[idx])
                    if not torch.isfinite(deployed).all() or float(abs(deployed.sum(1) - 1).max()) > 2e-06 or (not torch.equal(deployed[~active[:, 0]], original[idx][~active[:, 0]])):
                        raise RuntimeError('All finite normalized six-class probabilities and exact original gate fallback')
                    probabilities[arm][lo + start:lo + end] = deployed.numpy()
        path = F / 'chunks' / f'{len(receipts):05d}.json'
        cr = {'first_row': lo, 'end_row': hi, 'complete_six_class_probabilities_recomputed_both_arms': True, 'all_original_supervision_identity_verified': True, 'outside_availability_exact_original_probabilities': True, 'source_cache_receipt_SHA256': block['receipt_SHA256']}
        with path.open('x') as f:
            json.dump(cr, f, indent=2)
        receipts.append({'path': str(path), 'SHA256': sha(path)})
        cursor = hi
        state['completed_rows'] = cursor
        save()
    if cursor != 171645 or any((p.grad is not None for module in list(models.values()) + list(heads.values()) for p in module.parameters())):
        raise RuntimeError('Complete all-source no-gradient independent audit')
    for arm in ARMS:
        if any((not torch.equal(v, final[arm]['model_state'][k]) for k, v in models[arm].state_dict().items())) or any((not torch.equal(v, final[arm]['relation_readout_state'][k]) for k, v in heads[arm].state_dict().items())):
            raise RuntimeError('Actual audit model/readout/BN immutable')
    diagnostic = {}
    for arm in ARMS:
        p = torch.from_numpy(probabilities[arm])
        pred = p.argmax(1)
        maximum = p.max(1).values
        diagnostic[arm] = {'original_label_correct_candidate_rows': [int(((pred == y) & (y == k) & (conf > 0)).sum()) for k in range(6)], 'teacher_positive_rows_still_original_label': [int((teacher & (y == k) & (pred == y)).sum()) for k in range(6)], 'teacher_positive_rows_still_original_label_and_Q30': [int((teacher & (y == k) & (pred == y) & (maximum >= 0.999)).sum()) for k in range(6)]}
    prob_path = F / 'whole_TRAIN_paired_probabilities.npz'
    with prob_path.open('xb') as f:
        np.savez_compressed(f, keys=a['keys'], labels=a['labels'], confidence=a['confidence'], available=a['available'], sample_ids=a['sample_ids'], original_probabilities=original.numpy(), legacy_quality_control=probabilities[ARMS[0]], residual_quality_treatment=probabilities[ARMS[1]], teacher=teacher.numpy())
    if sha(result_path) != result_SHA or sha(component_path) != result['component_result_SHA256'] or sha(overlay_path) != result['source_overlay_result_SHA256'] or (sha(cache_proof_path) != result['independent_cache_audit_SHA256']) or (sha(baseline_path) != result['original_frozen_TRAIN_SHA256']) or (sha(cp) != result['checkpoint_SHA256']) or (sha(hp) != result['readout_SHA256']):
        raise RuntimeError('All training/source/model evidence immutable at audit finish')
    output = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'all_checks_passed': True, 'CPU': [7], 'GPU_used': False, 'row_count': cursor, 'physical_zero_loss_retained': 2620, 'paired_steps': 10436, 'training_run': arg.training_run, 'source_training_result_SHA256': result_SHA, 'precommitted_training_source_SHA256': sha(worker), 'original_frozen_TRAIN_SHA256': result['original_frozen_TRAIN_SHA256'], 'all_source_teacher_independently_recomputed': True, 'all10436_sampled_identities_and_source_class_confidence_exposure_recomputed': True, 'all_durable_pair_optimizer_scope_and_final_identity_verified': True, 'only192_existing_quality_entries_and1548_readout_changed': True, 'all_other_core_native_geometry_alpha_BN_bitwise_original': True, 'all171645_post_training_probabilities_independently_recomputed': True, 'all_availability_outside_exact_original_probabilities': True, 'probabilities_path': str(prob_path), 'probabilities_SHA256': sha(prob_path), 'TRAIN_internal_candidate_row_diagnostics_only': diagnostic, 'new_gradients_or_labels': False, 'HG002_read': False, 'HG00733_read': False, 'SIM_validation_read': False, 'caller_performance_or_model_adoption': False, 'elapsed_seconds': time.monotonic() - beg, 'sealed_audit_receipts': receipts, 'limitations': 'Independent training scope, teacher, sampler, frozen-state, optimizer and saved-layer probabilities; no replay of all gradient updates/global encoder and no caller benchmark. TRAIN row diagnostics are not independent SV event counts or generalization evidence. Complete four scenes27benchmarks and typed physical support must follow before any adoption.'}
    with (F / 'independent_paired_training_integrity.json').open('x') as f:
        json.dump(output, f, indent=2)
    state.update(status='COMPLETED', stage='formal_train_audit_complete_pending_full_caller_validation')
    save()
    print(json.dumps({k: v for k, v in output.items() if k != 'sealed_audit_receipts'}))
except BaseException as e:
    state.update(status='FAILED', error=str(e))
    save()
    raise
