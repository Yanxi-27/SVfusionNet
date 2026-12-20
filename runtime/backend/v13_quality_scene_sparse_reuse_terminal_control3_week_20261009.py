"""Strict missing-only reuse contract. Prepared; no running stage is modified.

This verifies sealed science inputs without rescanning their BAM windows or
repeating their neural inference. The independent all-row model audit still
follows a completed new run. Invalid sealed identities fail rather than becoming
missing rows. Unsealed files remain in the original directory.
"""
import hashlib
import json
from pathlib import Path
SOURCE_RUN = 'quality_pair_scene_probabilities_resume1_week_20261009_1'
NEW_RUN = 'quality_pair_scene_probabilities_resume1_missing_recovery1_week_20261009_1'
SOURCE_WORKER = 'prepare_v13_quality_four_scene_probabilities_resume1_control_recovery1_week_20261009.py'
SOURCE_GUARD = 'run_v13_quality_scene_probabilities_guard_resume1_control_recovery1_week_20261009.py'
RECOVERABLE_ERRORS = {'Fixed new four-hour deadline; sealed results retained', 'Actual all-own half-thread/RAM/disk/RSS protection'}
ARMS = ('retained', 'legacy_quality_control', 'residual_quality_treatment')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def array_sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def require_failed_exited(guard, actual_commands, source_paths, group_states=None):
    """Actual command inventory is mandatory; a historical RUNNING is not live."""
    group_states = group_states or {}
    error = guard.get('error')
    worker_protection = {'Fixed14280s/week protection', 'Fixed RAM/disk protection', 'Fixed stage deadline including all block-boundary waits'}
    protected_child_failure = any((error == 'Actual ' + group + ' scoring failed; preserve all sparse completed blocks' and state.get('status') == 'FAILED' and (state.get('error') in worker_protection) for group, state in group_states.items()))
    terminal_race_failure = error == 'All four full scenes complete and exited' and set(group_states) == {'SIM_validation', 'wholegenome_10x', 'wholegenome_5x', 'HG00733_native'} and any((s.get('status') == 'FAILED' and s.get('error') in worker_protection for s in group_states.values())) and all((s.get('status') == 'COMPLETED' or (s.get('status') == 'FAILED' and s.get('error') in worker_protection) for s in group_states.values())) and all((s.get('status') != 'COMPLETED' or s.get('completed_rows') == {'SIM_validation': 4212, 'wholegenome_10x': 112648, 'wholegenome_5x': 78284, 'HG00733_native': 150000}[g] for g, s in group_states.items()))
    if guard.get('status') != 'FAILED' or not (error in RECOVERABLE_ERRORS or protected_child_failure or terminal_race_failure):
        raise RuntimeError('Only actual fixed deadline/resource failure is recoverable; science mismatch is not')
    if any((s.get('status') == 'FAILED' and s.get('error') not in worker_protection for s in group_states.values())):
        raise RuntimeError('Any source worker scientific failure prevents resource/deadline recovery')
    if any((path in tokens for tokens in actual_commands for path in source_paths)):
        raise RuntimeError('All original producer/guard commands must actually exit before new recovery')
    return True

def sealed_inventory(folder, expected, safety=lambda: None):
    """Inventory every sparse sealed block; do not infer completeness from state."""
    folder = Path(folder)
    sealed = {}
    unsealed = []
    for path in sorted(folder.glob('*.json')):
        safety()
        if len(path.stem) != 5 or not path.stem.isdigit():
            raise RuntimeError('Original fixed numeric block identity')
        try:
            rec = json.loads(path.read_text())
        except json.JSONDecodeError:
            unsealed.append({'path': str(path), 'reason': 'unsealed_partial_JSON', 'SHA256': sha(path)})
            continue
        lo = int(path.stem) * 256
        hi = min(expected, lo + 256)
        npz = path.with_suffix('.npz')
        if lo >= expected or rec.get('first_row') != lo or rec.get('end_row') != hi or (not npz.exists()) or (sha(npz) != rec.get('NPZ_SHA256')) or (len(rec.get('cases', [])) != hi - lo) or any((rec.get(k) is not True for k in ['all_original_raw_read_inputs_bitwise_reproduced', 'other21_selection_geometry_padding_unchanged', 'all_three_full_six_class_paths_and_actual_new_whole_models_recomputed'])):
            raise RuntimeError('Closed source seal identity/SHA/scientific scope mismatch; never silently redo')
        errors = rec.get('probability_max_errors_so_far', {})
        if not errors or any((not isinstance(v, (int, float)) or not 0 <= v <= 0.0002 for v in errors.values())):
            raise RuntimeError('Source sealed probability scope/tolerance unchanged')
        sealed[lo // 256] = {'first_row': lo, 'end_row': hi, 'path': str(npz), 'NPZ_SHA256': rec['NPZ_SHA256'], 'receipt_path': str(path), 'receipt_SHA256': sha(path), 'receipt': rec}
    for path in sorted(folder.glob('*.npz')):
        if not path.with_suffix('.json').exists():
            unsealed.append({'path': str(path), 'reason': 'NPZ_without_closed_JSON', 'SHA256': sha(path)})
    return (sealed, unsealed)

def validate_closed_block(info, rows, keys, retained, geometry, np, safety=lambda: None):
    """Every raw row/key/array SHA, original geometry, gate and six-class output."""
    path, jp = (Path(info['path']), Path(info['receipt_path']))
    if sha(path) != info['NPZ_SHA256'] or sha(jp) != info['receipt_SHA256']:
        raise RuntimeError('Source seal immutable before reuse')
    rec, lo, hi = (info['receipt'], info['first_row'], info['end_row'])
    n = hi - lo
    if len(rows) != n:
        raise RuntimeError('Every original raw manifest row required for sealed reuse')
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k].copy() for k in z.files}
    required = {'candidate_keys', 'global_rows', 'available', 'original_quality', 'corrected_quality'}
    required.update(ARMS)
    required.update((arm + '_raw_branch' for arm in ARMS))
    required.update(('original_geometry_' + k for k in geometry))
    if set(a) != required:
        raise RuntimeError('All original science output arrays, no missing/added field')
    if not np.array_equal(a['candidate_keys'], keys[lo:hi]) or not np.array_equal(a['global_rows'], np.arange(lo, hi, dtype=np.int64)) or a['available'].shape != (n,) or (a['available'].dtype != np.dtype(bool)) or any((a[k].shape != (n, 128) for k in ['original_quality', 'corrected_quality'])) or any((not np.isfinite(a[k]).all() for k in ['original_quality', 'corrected_quality'])):
        raise RuntimeError('Entire original candidate identity and finite quality shapes')
    for arm in ARMS:
        for name in [arm, arm + '_raw_branch']:
            p = a[name]
            if p.shape != (n, 6) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or (not np.allclose(p.sum(1), np.ones(n), atol=2e-05, rtol=0)):
                raise RuntimeError('All six closed probabilities finite and normalized')
        if not np.array_equal(a[arm][~a['available']], retained[lo:hi][~a['available']]):
            raise RuntimeError('Availability exterior exactly original retained probabilities')
    if not np.array_equal(a['retained'], retained[lo:hi]) or not np.array_equal(a['retained_raw_branch'], retained[lo:hi]):
        raise RuntimeError('Retained probabilities unchanged for every reused row')
    for k, v in geometry.items():
        if not np.array_equal(a['original_geometry_' + k], v[lo:hi]):
            raise RuntimeError('Original whole trace geometry exact, no new geometry from new weights')
    other = [i for i in range(22) if i != 12]
    for j, row in enumerate(rows):
        safety()
        c = rec['cases'][j]
        if c['global_row'] != lo + j or c['key'] != str(keys[lo + j]) or c['raw_NPZ_path'] != row['path'] or (sha(row['path']) != c['raw_NPZ_SHA256']) or (bool(row['available']) != bool(a['available'][j])):
            raise RuntimeError('Every original raw path/key/availability/SHA identity')
        im = row['original_image']
        corrected = im.copy()
        corrected[:, 12] = a['corrected_quality'][j]
        if im.shape != (128, 22) or not np.array_equal(im[:, 12], a['original_quality'][j]) or (not np.array_equal(im[:, other], corrected[:, other])) or (not np.array_equal(im[im[:, 21] == 0], corrected[im[:, 21] == 0])):
            raise RuntimeError('Whole original image, other21 and padding unchanged')
        inputs = {'original_image': im, 'corrected_image': corrected, 'tokens': row['tokens'], 'context': row['context'], 'relations': row['relations'], 'padding_mask': row['padding_mask']}
        if set(c['input_arrays_SHA256']) != set(inputs) or any((array_sha(v) != c['input_arrays_SHA256'][k] for k, v in inputs.items())):
            raise RuntimeError('Every complete old/new raw science input array SHA exact')
        if len(c['complete_endpoint_receipts']) != 2:
            raise RuntimeError('Both complete original endpoint count receipts')
        for ep, expected_ep in zip(c['complete_endpoint_receipts'], row['endpoints']):
            if any((ep[k] != expected_ep[k] for k in ['chrom', 'anchor', 'start', 'end'])) or ep.get('all_records_counted_no_truncation') is not True or any((not isinstance(ep[k], int) or ep[k] < 0 for k in ['all_alignment_records', 'original_builder_eligible', 'eligible_query_bases', 'retained_objects'])) or (ep['original_builder_eligible'] > ep['all_alignment_records']) or (ep['retained_objects'] > min(128, ep['original_builder_eligible'])):
                raise RuntimeError('Complete original endpoint identity and non-truncated bounded selection')
        if sha(row['path']) != c['raw_NPZ_SHA256']:
            raise RuntimeError('Raw source immutable through reuse validation')
    if sha(path) != info['NPZ_SHA256'] or sha(jp) != info['receipt_SHA256']:
        raise RuntimeError('Source seal immutable through reuse')
    return {'quality_changed_tensor_rows': int(np.count_nonzero(a['original_quality'] != a['corrected_quality'])), 'row_count': n, 'source_block_SHA256': info['NPZ_SHA256'], 'source_receipt_SHA256': info['receipt_SHA256'], 'all_original_array_and_candidate_identities_verified': True, 'BAM_or_neural_inference_repeated_for_reused_rows': False, 'independent_all_row_probability_audit_still_required': True}
