import ast,collections,copy,hashlib,json,math,statistics,time,typing
from pathlib import Path
import numpy as np
def original25(m, p, t, q, initial):
    prior = str(m.get('svtype_prior', 'UNK')).upper()
    anchors = [m['candidate_start']]
    if prior != 'INS':
        if m.get('mate_chrom') == m['chrom'] and m.get('mate_pos') is not None:
            anchors.append(m['mate_pos'])
        elif m.get('mate_chrom') is None:
            anchors.append(m['candidate_end'])
    dist = min((abs(t['start'] - x) for x in anchors)) if t['chrom'] == m['chrom'] else 1000000000.0
    depth = float(m.get('depth_mean', 0))
    support = float(m.get('support', 0))
    vals = [math.log(max(float(v), 1e-12)) for v in p] + [float(t['svtype'] == v) for v in ('DEL', 'INS', 'DUP', 'INV', 'BND')] + [math.log1p(q['support']), q['support_fraction'], math.log1p(q['local_depth']), math.log1p(abs(t['svlen'])), float(m.get('candidate_score', 0)), float('candidate_score' in m), math.log1p(max(0, support)), float('support' in m), math.log1p(max(0, depth)), float(depth > 0), float(m.get('repeat_flag', 0)), float(prior == t['svtype']), math.log1p(dist), initial]
    byslot = {0: math.log(max(float(p[0]), 1e-12)), 1: math.log(max(float(p[1]), 1e-12)), 2: math.log(max(float(p[2]), 1e-12)), 3: math.log(max(float(p[3]), 1e-12)), 4: math.log(max(float(p[4]), 1e-12)), 5: math.log(max(float(p[5]), 1e-12))}
    byslot.update({6 + j: int(t['svtype'] == typ) for j, typ in enumerate(['DEL', 'INS', 'DUP', 'INV', 'BND'])})
    byslot.update({11: math.log(1 + q['support']), 12: q['support'] / q['local_depth'], 13: math.log(1 + q['local_depth']), 14: math.log(1 + abs(t['svlen'])), 15: float(m.get('candidate_score', 0)), 16: int('candidate_score' in m), 17: math.log(1 + max(0, float(m.get('support', 0)))), 18: int('support' in m), 19: math.log(1 + max(0, float(m.get('depth_mean', 0)))), 20: int(float(m.get('depth_mean', 0)) > 0), 21: float(m.get('repeat_flag', 0)), 22: int(prior == t['svtype']), 23: math.log(1 + dist), 24: initial})
    assert set(byslot) == set(range(25)) and len(vals) == 25 and all((math.isfinite(v) for v in vals))
    np.testing.assert_allclose(vals, [byslot[i] for i in range(25)], rtol=1e-07, atol=1e-07)
    return vals
def extra(q, target_length, expected_digest=None):
    ids = q.get('molecule_IDs', [])
    events = q.get('actual_molecule_events', [])
    if not ids or not events:
        return [0.0] * 7
    assert len(ids) == len(set(ids)) == q['support']
    pid = hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert pid == q['molecule_IDs_SHA256']
    if expected_digest is not None and expected_digest != pid:
        return [0.0] * 7
    if not (q.get('complete_within_declared_caps') or q.get('every_competing_component_and_all_member_events_previously_independently_audited')):
        return [0.0] * 7
    lengths = collections.defaultdict(list)
    positions = collections.defaultdict(list)
    sources = []
    for ev in events:
        assert ev['rid'] in ids and ev.get('MAPQ', 20) >= 20
        lengths[ev['rid']].append(abs(ev['svlen']))
        positions[ev['rid']].append(ev['start'])
        sources.append(ev.get('source', None))
    if set(lengths) != set(ids):
        return [0.0] * 7
    lm = [statistics.median(lengths[k]) for k in sorted(ids)]
    pm = [statistics.median(positions[k]) for k in sorted(ids)]
    med = statistics.median(lm)
    mad = statistics.median((abs(x - med) for x in lm))
    pos = statistics.median(pm)
    posmad = statistics.median((abs(x - pos) for x in pm))
    assert med >= 50 and target_length >= 50
    values = [1.0, math.log1p(med), math.log1p(mad), mad / med, math.log1p(posmad), math.log(med / target_length), sum((x == 0 for x in sources)) / len(sources)]
    assert all((math.isfinite(x) for x in values))
    return values

def audit_extra(q, target_length, expected_digest, values):
    ids = q.get('molecule_IDs', [])
    evs = q.get('actual_molecule_events', [])
    complete = q.get('complete_within_declared_caps') or q.get('every_competing_component_and_all_member_events_previously_independently_audited')
    identifier = hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    qualified = bool(ids and evs and complete and (expected_digest is None or expected_digest == identifier) and ({e['rid'] for e in evs} == set(ids)))
    if not qualified:
        assert values == [0.0] * 7
        return
    lm = np.asarray([np.median([abs(e['svlen']) for e in evs if e['rid'] == rid]) for rid in ids], dtype=np.float64)
    pm = np.asarray([np.median([e['start'] for e in evs if e['rid'] == rid]) for rid in ids], dtype=np.float64)
    m = float(np.median(lm))
    disp = float(np.median(np.abs(lm - m)))
    pd = float(np.median(np.abs(pm - np.median(pm))))
    direct = np.asarray([1, np.log1p(m), np.log1p(disp), disp / m, np.log1p(pd), np.log(m / target_length), np.mean([e.get('source') == 0 for e in evs])])
    np.testing.assert_allclose(values, direct, atol=1e-12, rtol=1e-12)
