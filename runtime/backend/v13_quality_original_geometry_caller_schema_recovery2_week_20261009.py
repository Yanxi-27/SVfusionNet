"""Decode immutable original geometry; score/support come from the current arm.

The decoding operations match v13_cached_score_decode_chain before its NMS.
No new latent geometry, source QUAL or truth selects an output. Low-score
records remain in the original Soft-NMS order; they cannot be emitted at Q30.
"""
import copy
import math

def decode_one(row, probabilities, geometry):
    import numpy as np
    from svfusionnet.constants import IDX_TO_LABEL, LABEL_TO_IDX
    from svfusionnet.data.vcf_utils import decode_prediction_to_record
    from svfusionnet.inference.pipeline import _decode_binned_prediction
    from v13_cached_score_decode_chain import refinement_from_meta
    p = np.asarray(probabilities)
    if p.shape != (6,) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or (not np.isclose(p.sum(), 1, atol=2e-06)):
        raise RuntimeError('All current six-class probabilities')
    typ = IDX_TO_LABEL[int(p.argmax())]
    none = float(p[LABEL_TO_IDX['NONE']])
    if typ == 'NONE' or none >= 0.5 or 1 - none < 0.3:
        return []
    chains = row.get('chain_geometry', {}).get(typ, [])
    if typ == 'BND' and (not chains) and (row.get('mate_chrom') is None or row.get('mate_pos') is None):
        return []
    ds, de, length, bpb, lenb = _decode_binned_prediction(geometry['bp_bin_logits'], geometry['len_bin_logits'], 0, 0, 0, 0, bp_residual=geometry['bp_residual'], len_residual=geometry['len_residual'])
    record = decode_prediction_to_record(chrom=row['chrom'], candidate_start=int(row['candidate_start']), candidate_end=int(row['candidate_end']), predicted_svtype=typ, class_prob=float(p.max()), delta_start=ds, delta_end=de, svlen_pred=length, bp_from_bin=bpb, len_from_bin=lenb, support=float(row.get('support', 0)), depth_mean=float(row.get('depth_mean', 1)), gt_index=None, af_pred=None, orientation=row.get('orientation_pattern', '.'), mate_chrom=row.get('mate_chrom'), mate_pos=row.get('mate_pos'), mate_orientation=row.get('mate_orientation'))
    refinement = refinement_from_meta(row, typ)
    if refinement.applied:
        if typ == 'DEL':
            record.start = int(refinement.start)
            record.end = int(refinement.end)
            record.svlen = -max(1, int(refinement.svlen))
        elif typ == 'INS':
            record.start = int(refinement.start)
            record.end = record.start + 1
            record.svlen = max(1, int(refinement.svlen))
    records = []
    if chains and (typ in {'DUP', 'INV', 'BND'} or not refinement.applied):
        for chain in chains:
            recovered = copy.copy(record)
            recovered.start = int(chain['start'])
            recovered.end = int(chain['end'])
            recovered.svlen = int(chain['svlen']) * (-1 if typ == 'DEL' else 1)
            recovered.support = int(chain['unique_read_support'])
            if typ == 'BND':
                recovered.mate_chrom = chain['mate_chrom']
                recovered.mate_pos = int(chain['mate_pos'])
                recovered.orientation = chain['orientation']
                recovered.mate_orientation = chain['mate_orientation']
            records.append(recovered)
    else:
        records.append(record)
    return [r for r in records if r.svtype == 'BND' or abs(int(r.svlen or 0)) >= 50]

def original_nms(records):
    from svfusionnet.data.vcf_utils import deduplicate_records
    from svfusionnet.inference.pipeline import _type_aware_nms
    from v13_score_policy import filter_after_nms
    from v13_quality_fixed_typed_molecules_week_20261009 import geometry_record
    records = copy.deepcopy(records)
    before = {id(r): geometry_record(r) for r in records}
    before_qual = {id(r): float(r.qual) for r in records}
    other = [r for r in records if r.svtype != 'BND']
    canonical = {}
    for r in records:
        if r.svtype != 'BND':
            continue
        key = tuple(sorted([(r.chrom, r.start, r.orientation), (r.mate_chrom, r.mate_pos, r.mate_orientation)]))
        if key not in canonical or r.qual > canonical[key].qual:
            canonical[key] = r
    final = _type_aware_nms(deduplicate_records(other), cluster_window=500, use_soft_nms=True) + list(canonical.values())
    for r in final:
        if id(r) not in before or geometry_record(r) != before[id(r)]:
            raise RuntimeError('Original NMS cannot introduce another event or geometry')
        if not math.isfinite(float(r.qual)) or float(r.qual) > before_qual[id(r)] + 1e-10:
            raise RuntimeError('Only current-arm QUAL, with original NMS reductions')
    return filter_after_nms(final, 30)

def fixed_truvari_command(executable, truth, call, output, reference, base_sample, call_sample, size):
    if size not in (0.3, 0.7):
        raise ValueError('Fixed fair size protocols')
    return [str(executable), 'bench', '-b', str(truth), '-c', str(call), '-o', str(output), '-f', str(reference), '-r', '500', '-p', '0', '-P', str(size), '--sizemin', '50', '--sizefilt', '50', '--sizemax', '1000000000', '--passonly', '--pick', 'single', '--bSample', str(base_sample), '--cSample', str(call_sample)]

def verify_benchmark_summary(summary, truth_count):
    if summary['base cnt'] != truth_count:
        raise RuntimeError('Full reference truth count; no BED or contig truth exclusion')
    for field in ['TP-base', 'TP-comp', 'FP', 'FN', 'base cnt', 'comp cnt']:
        if type(summary[field]) is not int or summary[field] < 0:
            raise RuntimeError('Actual nonnegative complete TP/FP/FN counts')
    if summary['TP-base'] + summary['FN'] != truth_count or summary['TP-comp'] + summary['FP'] != summary['comp cnt']:
        raise RuntimeError('Independent full count conservation')
    base = summary['TP-base'] + summary['FN']
    comp = summary['TP-comp'] + summary['FP']
    if not base or not comp:
        expected = (None, None, None)
    else:
        precision = summary['TP-comp'] / comp
        recall = summary['TP-base'] / base
        expected = (precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else None)
    for field, value in zip(['precision', 'recall', 'f1'], expected):
        actual = summary[field]
        if value is None:
            if actual is not None:
                raise RuntimeError('Actual installed Truvari undefined metric remains None')
        elif not isinstance(actual, (int, float)) or isinstance(actual, bool) or (not math.isfinite(actual)) or (abs(actual - value) > 1e-08):
            raise RuntimeError('Independent precision/recall/F1 arithmetic')
    return {'metric_defined': {k: summary[k] is not None for k in ['precision', 'recall', 'f1']}}
