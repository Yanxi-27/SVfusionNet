import ast,collections,copy,hashlib,json,math,statistics,time,typing
from pathlib import Path
import numpy as np
class Unknown(Exception):
    pass

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def record(r):
    return dict(read_id=str(r.query_name), chrom=r.reference_name, reference_start=int(r.reference_start), reference_end=int(r.reference_end or r.reference_start), flag=int(r.flag), MAPQ=int(r.mapping_quality), CIGAR=[list(x) for x in r.cigartuples or []], SA=str(r.get_tag('SA')) if r.has_tag('SA') else None)

def actual_event_keys(r):
    p = r['reference_start']
    rev = bool(r['flag'] & 16)
    for op, n in r['CIGAR']:
        if op == 1:
            yield (r['read_id'], r['chrom'], p, n, rev)
        if op in (0, 2, 3, 7, 8):
            p += n

def replacement_plan(old_slots, required):
    """Minimal capacity intervention: padding, redundant copies, last background."""
    plan = dict(old_slots)
    present = set(plan.values())
    missing = sorted(set(required) - present)
    counts = collections.Counter(plan.values())
    candidates = []
    for i in reversed(range(128)):
        h = plan.get(i)
        if h in required and counts[h] <= 1:
            continue
        candidates.append((0 if h is None else 1 if counts[h] > 1 else 2, -i, i))
        if h is not None:
            counts[h] -= 1
    candidates.sort()
    if len(missing) > len(candidates):
        raise Unknown('full_target_exceeds128_capacity_no_subset_selected')
    changes = []
    for h, (_, _, i) in zip(missing, candidates):
        changes.append(dict(index=i, old_record_digest=plan.get(i), new_record_digest=h))
        plan[i] = h
    if set(required) - set(plan.values()):
        raise Unknown('complete_source_not_represented_after_capacity_plan')
    return (plan, changes)
