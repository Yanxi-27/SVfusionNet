"""Prepared finite caller integration. No deployment, authorization or run here."""
import copy
import hashlib
import json
from pathlib import Path
from v13_NMS_finite_guard_snapshot_adapter_review_only_20261009 import (
    bind_saved_same_arm, compile_guarded_functions,
    protect_merge as proposal_merge, protect_score as proposal_score)

SNAPSHOT = Path('/home/xlliu/SVFusionNet_work/v13/features/INS_final_loss_NMS_source_snapshot_20261009_1.json')
SNAPSHOT_SHA = '177b91f2e3b7b7e35ebb5f09273d62dccf4e765e0131a061afcfd252c359624f'
POLICY_ID = 'V13_FINITE_NMS_TWO_PREDICATES_NEW_FOUR_SCENE_EXPERIMENT'


def load_snapshot():
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != SNAPSHOT_SHA:
        raise RuntimeError('Pinned actual NMS snapshot; no changed scientific source')
    return json.loads(SNAPSHOT.read_text())


def bind(record, decision, receipt):
    if (record.qual < 15) != (decision['status'] == 'below_physical_scan_Q15'):
        raise RuntimeError('Every own-arm scan boundary must match its decoded QUAL')
    if record.svtype == 'BND' and receipt is not None:
        if abs(float(record.qual)-float(decision['initial_QUAL'])) > 1e-10:
            raise ValueError('Exact own-arm initial BND QUAL')
        actual=dict(svtype='BND',chrom=str(record.chrom),start=int(record.start),
                    end=int(record.end),svlen=abs(int(record.svlen or 0)),
                    mate_chrom=str(record.mate_chrom),mate_pos=int(record.mate_pos),
                    orientation=str(record.orientation),mate_orientation=str(record.mate_orientation))
        if (decision['hypothesis_identity'] != receipt['hypothesis_identity']
                or receipt['target_original_geometry'] != actual):
            raise ValueError('Exact full BND endpoints/orientations unchanged')
        record._nms_initial_QUAL=float(record.qual)
        record._nms_same_arm_scan_decision=copy.deepcopy(decision)
        record._nms_saved_evidence=dict(verified=False,reason='BND_original_separate_canonicalization_no_finite_NMS')
        return record
    return bind_saved_same_arm(record, decision, receipt)


def operation(kind, affected, other):
    return dict(kind=kind, affected_id=affected.id, other_id=other.id,
                affected_hypothesis_identity=affected._fixed_hypothesis,
                other_hypothesis_identity=other._fixed_hypothesis,
                affected_initial_QUAL=affected._nms_initial_QUAL,
                other_initial_QUAL=other._nms_initial_QUAL,
                affected_current_QUAL=float(affected.qual),
                other_current_QUAL=float(other.qual))


def nms(records, snapshot=None):
    """Compile original algorithm with exactly the two reviewed predicates.

    Return a fresh per-arm operation list. Never reuse a list between arms.
    Binding occurs before records enter NMS and cannot be borrowed across arms.
    """
    import math
    rr = copy.deepcopy(records)
    if any(not hasattr(r, '_nms_saved_evidence') for r in rr):
        raise RuntimeError('Every NMS input requires its own-arm saved decision')
    before = {id(r): (r.chrom, r.start, r.end, r.svtype, r.svlen, float(r.qual)) for r in rr}
    dd, ss = compile_guarded_functions(snapshot or load_snapshot())
    ops = []

    def merge(a, b):
        protected = proposal_merge(a, b)
        if protected:
            ops.append(operation('INS_endpoint_dedup_protected', a, b))
        return protected

    def score(a, b):
        protected = proposal_score(a, b)
        if protected:
            ops.append(operation('below_Q15_unscanned_suppression_protected', a, b))
        return protected

    # Each compile creates a private namespace; no cross-arm callback alias.
    dd.__globals__['protect_merge'] = merge
    ss.__globals__['protect_score'] = score
    other = [r for r in rr if r.svtype != 'BND']
    canonical = {}
    for r in rr:
        if r.svtype == 'BND':
            k = tuple(sorted([(r.chrom, r.start, r.orientation),
                              (r.mate_chrom, r.mate_pos, r.mate_orientation)]))
            if k not in canonical or r.qual > canonical[k].qual:
                canonical[k] = r
    final = ss(dd(other), cluster_window=500) + list(canonical.values())
    for r in final:
        c, start, end, typ, length, qual = before[id(r)]
        if ((r.chrom, r.start, r.end, r.svtype, r.svlen) != (c, start, end, typ, length)
                or not math.isfinite(r.qual) or r.qual > qual + 1e-10):
            raise RuntimeError('Only original frozen geometry and current-arm QUAL reductions')
    return [r for r in final if float(f'{r.qual:.2f}') >= 30], ops
