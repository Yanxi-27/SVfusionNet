import ast,collections,copy,hashlib,json,math,statistics,time,typing
from pathlib import Path
import numpy as np
from v13_exact_saved_event_binding_contract_20261012 import identity
def certificate(q):
    if not q or not q.get('available') or (not q.get('emitted_by_fixed_policy')):
        return None
    if not (q.get('complete_within_declared_caps') is True or q.get('every_competing_component_and_all_member_events_previously_independently_audited') is True):
        return None
    t = q['target_original_geometry']
    ms = q.get('actual_molecule_events', [])
    ids = q.get('molecule_IDs', [])
    if t['svtype'] not in ('DEL', 'INS') or abs(t['svlen']) < 50:
        return None
    if len(ids) < 2 or len(ids) != len(set(ids)) or len(ms) != len(ids) or (sorted((m['rid'] for m in ms)) != sorted(ids)):
        return None
    if q['support'] != len(ids) or q['local_depth'] < len(ids) or (not math.isfinite(q['support_fraction'])) or (abs(q['support_fraction'] - len(ids) / q['local_depth']) > 1e-06) or (q['support_fraction'] < 0.15 - 1e-06):
        return None
    events = []
    for m in ms:
        e = m.get('physical_event')
        if not e or e['rid'] != m['rid'] or e['chr1'] != t['chrom'] or (e['chr2'] != t['chrom']) or (min(e['a']['mapq'], e['b']['mapq']) < 20):
            return None
        if abs(m['svlen']) < 50 or m['start'] != e['pos1'] or abs(m['start'] - t['start']) > 100 or (min(abs(m['svlen']), abs(t['svlen'])) < 0.7 * max(abs(m['svlen']), abs(t['svlen']))):
            return None
        if t['svtype'] == 'INS' and (not (e['source'] == 0 and e['rgap'] == 0 and (e['qgap'] == abs(m['svlen'])))):
            return None
        if t['svtype'] == 'DEL' and (not (e['source'] == 1 and e['qgap'] == 0 and (e['rgap'] == abs(m['svlen'])))):
            return None
        events.append(identity(e))
    return dict(target=t, molecule_IDs=sorted(ids), events=sorted(events))

def independent_certificate(q):
    from v13_quality_fixed_typed_molecules_week_20261009 import event_geometry
    from v13_exact_saved_event_binding_contract_20261012 import independent_event_id
    if not q or q.get('available') is not True or q.get('emitted_by_fixed_policy') is not True:
        return None
    if not any((q.get(k) is True for k in ('complete_within_declared_caps', 'every_competing_component_and_all_member_events_previously_independently_audited'))):
        return None
    t = q['target_original_geometry']
    names = q.get('molecule_IDs', [])
    ms = q.get('actual_molecule_events', [])
    if t['svtype'] not in ('DEL', 'INS') or abs(t['svlen']) < 50 or len(names) < 2 or (len(names) != len(set(names))) or (len(ms) != len(names)):
        return None
    if sorted((m['rid'] for m in ms)) != sorted(names) or q['support'] != len(names) or q['local_depth'] < len(names):
        return None
    ratio = len(names) / q['local_depth']
    if not math.isfinite(q['support_fraction']) or abs(q['support_fraction'] - ratio) > 1e-06 or ratio < 0.15 - 1e-06:
        return None
    projected = []
    for m in ms:
        e = m.get('physical_event')
        if not e or e['rid'] != m['rid'] or e['chr1'] != t['chrom'] or (e['chr2'] != t['chrom']):
            return None
        actual = event_geometry(e, t['svtype'], t)
        if actual is None or abs(m['svlen']) < 50 or m['start'] != e['pos1'] or (abs(m['start'] - t['start']) > 100):
            return None
        if min(abs(m['svlen']), abs(t['svlen'])) / max(abs(m['svlen']), abs(t['svlen'])) < 0.7:
            return None
        if t['svtype'] == 'DEL':
            if e['source'] != 1 or e['qgap'] != 0 or e['rgap'] != abs(m['svlen']):
                return None
        elif e['source'] != 0 or e['rgap'] != 0 or e['qgap'] != abs(m['svlen']):
            return None
        projected.append(independent_event_id(e))
    return dict(target=t, molecule_IDs=sorted(names), events=sorted(projected))

def source_number_fixture_checks():
    import copy

    def make(typ):
        t = dict(svtype=typ, chrom='chr1', start=100, end=160 if typ == 'DEL' else 101, svlen=60)
        ms = []
        for rid in ('r1', 'r2'):
            e = dict(rid=rid, source=1 if typ == 'DEL' else 0, chr1='chr1', chr2='chr1', pos1=100, pos2=160 if typ == 'DEL' else 100, qgap=0 if typ == 'DEL' else 60, rgap=60 if typ == 'DEL' else 0, a=dict(mapq=30, reverse=False), b=dict(mapq=30, reverse=False))
            ms.append(dict(rid=rid, start=100, svlen=60, physical_event=e))
        return dict(available=True, emitted_by_fixed_policy=True, complete_within_declared_caps=True, target_original_geometry=t, actual_molecule_events=ms, molecule_IDs=['r1', 'r2'], support=2, local_depth=4, support_fraction=0.5)
    tests = 0
    for typ in ('DEL', 'INS'):
        q = make(typ)
        assert certificate(q) == independent_certificate(q) and certificate(q)
        tests += 1
        for tag, change in [('wrong_signature_source', lambda q: q['actual_molecule_events'][0]['physical_event'].update(source=0 if typ == 'DEL' else 1)), ('low_MAPQ', lambda q: q['actual_molecule_events'][0]['physical_event']['a'].update(mapq=19)), ('outside_anchor', lambda q: q['target_original_geometry'].update(start=250)), ('length_conflict', lambda q: q['target_original_geometry'].update(svlen=200)), ('insufficient_support', lambda q: q.update(support=1)), ('unknown_complete', lambda q: q.update(complete_within_declared_caps=False))]:
            z = copy.deepcopy(q)
            change(z)
            assert certificate(z) is None and independent_certificate(z) is None, (typ, tag)
            tests += 1
    return tests
