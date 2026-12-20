"""Truth-blind support for a FIXED original output hypothesis, shared by all arms.

Counts actual query names, including type-correct SA for rare SVs. Never changes
neural probabilities, labels or output geometry. A capped, unknown or ambiguous
scan is UNRESOLVED, not a NONE label. This is a new caller policy; its impact must
be reported separately from the old low-depth/Q40 one-molecule policy.
"""
import collections
import hashlib
import json
import math
import statistics
import time

TYPES = ('DEL', 'INS', 'DUP', 'INV', 'BND')
POLICY = {
    'schema': 'V13_fixed_original_hypothesis_typed_molecules_week_20261009_v1',
    'QUAL': 30, 'minimum_support': 2, 'minimum_support_fraction': .15,
    'minimum_SV_bp': 50, 'minimum_MAPQ': 20,
    'position_tolerance_bp': 100, 'minimum_length_ratio': .7,
    'per_endpoint_alignment_cap': 4000, 'event_cap': 2000,
    'per_hypothesis_seconds': 5,
    'unknown_or_ambiguous_is_NOT_NONE': True,
    'all_three_arms_use_identical_policy': True,
    'new_output_geometry': False, 'truth_used_for_emission': False,
    'legacy_lowdepth_Q40_one_support_branch_enabled': False,
}


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def geometry_record(record):
    typ = str(record.svtype)
    if typ not in TYPES:
        raise ValueError('Five original SV types only')
    out = {'svtype': typ, 'chrom': str(record.chrom), 'start': int(record.start),
           'end': int(record.end), 'svlen': abs(int(record.svlen or 0))}
    if typ == 'BND':
        if record.mate_chrom is None or record.mate_pos is None:
            raise ValueError('Original BND second endpoint required')
        out.update(mate_chrom=str(record.mate_chrom), mate_pos=int(record.mate_pos),
                   orientation=str(record.orientation),
                   mate_orientation=str(record.mate_orientation))
        if out['orientation'] not in ('FWD', 'REV') or out['mate_orientation'] not in ('FWD', 'REV'):
            raise ValueError('Actual original BND endpoint orientations required')
    elif out['svlen'] < 50:
        raise ValueError('Fixed SV50 scope')
    return out


def identity(candidate_key, target, input_extent):
    if not isinstance(candidate_key, str) or len(candidate_key) != 64:
        raise ValueError('Original unique 64-character candidate key')
    return digest_object({'key': candidate_key, 'target_original_geometry': target,
                          'fixed_input_extent': int(input_extent), 'policy': POLICY})


def length_matches(a, b):
    return a > 0 and b > 0 and min(a, b) / max(a, b) >= .7


def event_geometry(event, typ, target):
    """Return only a real CIGAR/SA event of the requested type and orientation."""
    a, b = event['a'], event['b']
    if min(a['mapq'], b['mapq']) < 20:
        return None
    source = int(event['source'])
    if source == 2:
        if not event['qlen_agree'] or min(a['qspan'], b['qspan']) < 50:
            return None
    if typ in ('DEL', 'INS'):
        if event['chr1'] != target['chrom'] or event['chr2'] != target['chrom']:
            return None
        if source not in (2, 1 if typ == 'DEL' else 0):
            return None
        if source == 2 and (a['reverse'] != b['reverse'] or
                abs(event['qgap']) > max(50, .25 * min(a['qspan'], b['qspan']))):
            return None
        delta = event['rgap'] - event['qgap']
        if (typ == 'DEL' and delta < 50) or (typ == 'INS' and delta > -50):
            return None
        if typ == 'DEL':
            start, end = sorted((int(event['pos1']), int(event['pos2'])))
        else:
            start = int(round((event['pos1'] + event['pos2']) / 2))
            end = start + 1
        return {'start': start, 'end': end, 'svlen': abs(int(delta))}
    if source != 2 or abs(event['qgap']) > min(1000, max(100, .2 * a['qlen'])):
        return None
    if typ in ('DUP', 'INV'):
        if event['chr1'] != target['chrom'] or event['chr2'] != target['chrom']:
            return None
        opposite = a['reverse'] != b['reverse']
        if (typ == 'INV' and not opposite) or (typ == 'DUP' and (opposite or event['rgap'] > -50)):
            return None
        start, end = sorted((int(event['pos1']), int(event['pos2'])))
        if end - start < 50:
            return None
        return {'start': start, 'end': end, 'svlen': end - start}
    if event['chr1'] == event['chr2']:
        return None
    alternatives = [
        (event['chr1'], event['pos1'], not a['reverse'],
         event['chr2'], event['pos2'], b['reverse']),
        (event['chr2'], event['pos2'], b['reverse'],
         event['chr1'], event['pos1'], not a['reverse']),
    ]
    for chrom, pos, forward, mate_chrom, mate_pos, mate_forward in alternatives:
        if (chrom == target['chrom'] and mate_chrom == target['mate_chrom']
                and ('FWD' if forward else 'REV') == target['orientation']
                and ('FWD' if mate_forward else 'REV') == target['mate_orientation']):
            return {'start': int(pos), 'end': int(pos)+1, 'svlen': 0,
                    'mate_pos': int(mate_pos)}
    return None


def compatible(value, reference, typ):
    if abs(value['start'] - reference['start']) > 100:
        return False
    if typ == 'BND':
        return abs(value['mate_pos'] - reference['mate_pos']) <= 100
    if typ != 'INS' and abs(value['end'] - reference['end']) > 100:
        return False
    return length_matches(value['svlen'], reference['svlen'])


def bound_clusters(events, target, input_extent, safety=lambda: None):
    """IDs are reconstructed here; a cached support number is never evidence."""
    typ = target['svtype']
    hypotheses = {}
    for event in events:
        value = event_geometry(event, typ, target)
        if value is None or not compatible(value, target, typ):
            continue
        # For INS the original input extent and frozen output must identify the
        # same physical allele. Never refine to the strongest nearby insertion.
        if typ == 'INS' and not length_matches(value['svlen'], int(input_extent)):
            continue
        value.update(rid=str(event['rid']), source=int(event['source']),
                     MAPQ=min(int(event['a']['mapq']), int(event['b']['mapq'])),
                     physical_event=event)
        key = (value['rid'], value['start'], value['end'], value['svlen'], value.get('mate_pos'))
        if key not in hypotheses or value['MAPQ'] > hypotheses[key]['MAPQ']:
            hypotheses[key] = value
    values = list(hypotheses.values())
    clusters = {}
    for seed in values:
        safety()
        members = {}
        for value in values:
            if not compatible(value, seed, typ):
                continue
            old = members.get(value['rid'])
            if old is None or (value['MAPQ'], -abs(value['start']-target['start'])) > (
                    old['MAPQ'], -abs(old['start']-target['start'])):
                members[value['rid']] = value
        representative = dict(target)
        for field in ['start', 'end', 'svlen'] + (['mate_pos'] if typ == 'BND' else []):
            representative[field] = int(round(statistics.median(v[field] for v in members.values())))
        if not compatible(representative, target, typ):
            continue
        key = tuple(sorted(members))
        clusters[key] = {'geometry': representative,
                         'molecules': [members[k] for k in sorted(members)]}
    ordered = sorted(clusters.values(), key=lambda c: (
        -len(c['molecules']), -sum(v['MAPQ'] for v in c['molecules']),
        abs(c['geometry']['start']-target['start']),
        digest_object(c)))
    if not ordered:
        return [], False
    best = ordered[0]
    ambiguous = any(len(c['molecules']) >= 2 and not compatible(
        c['geometry'], best['geometry'], typ) for c in ordered[1:])
    return best['molecules'], ambiguous


def evidence(bam, row, target, input_extent, safety=lambda: None):
    """Fresh bounded physical scan. Limits return explicit UNRESOLVED receipts."""
    from v13_relation_features import read_events
    typ = target['svtype']
    key = identity(str(row['v13_relation_key']), target, input_extent)
    base = {'hypothesis_identity': key, 'candidate_key': str(row['v13_relation_key']),
            'target_original_geometry': target, 'input_extent': int(input_extent),
            'policy_SHA256': digest_object(POLICY), 'truth_used': False,
            'neural_probabilities_or_labels_changed': False,
            'geometry_changed': False, 'old_count_only_cache_reused': False}

    def unresolved(reason, **extra):
        return dict(base, status='UNRESOLVED', available=False, reason=reason,
                    emitted_by_fixed_policy=False, **extra)

    if typ == 'INS' and (int(input_extent) < 50 or not length_matches(
            int(input_extent), target['svlen'])):
        return unresolved('original_INS_input_extent_unknown_or_other_allele')
    sites = [(target['chrom'], target['start'])]
    sites.append((target['mate_chrom'], target['mate_pos']) if typ == 'BND'
                 else (target['chrom'], target['end']))
    sites = list(dict.fromkeys(sites))
    if any(c not in bam.references or p < 0 or p >= bam.get_reference_length(c) for c, p in sites):
        return unresolved('original_target_endpoint_absent_or_out_of_bounds')
    reads, depth = {}, [set() for _ in sites]
    scanned = 0
    started = time.monotonic()

    def gate():
        safety()
        if time.monotonic()-started > POLICY['per_hypothesis_seconds']:
            raise TimeoutError('hypothesis_wall_budget')

    try:
        for chrom, pos in sites:
            for n, read in enumerate(bam.fetch(chrom, max(0, pos-128),
                                             min(bam.get_reference_length(chrom), pos+129))):
                scanned += 1
                if n >= 4000:
                    return unresolved('alignment_cap', alignments_scanned=scanned)
                if n % 128 == 0:
                    gate()
                if read.is_unmapped or read.is_secondary or read.is_duplicate or read.mapping_quality < 20:
                    continue
                rid = str(read.query_name)
                if not rid:
                    return unresolved('missing_actual_molecule_name')
                reads[(rid, read.reference_name, read.reference_start,
                       read.is_reverse, read.is_supplementary)] = read
                for j, (cc, point) in enumerate(sites):
                    if read.reference_name == cc and read.reference_start <= point < read.reference_end:
                        depth[j].add(rid)
        events, seen, malformed = [], set(), 0
        for read in reads.values():
            gate()
            found, bad = read_events(read)
            malformed += bad
            for event in found:
                ek = (str(event['rid']), event['source'], event['chr1'], event['chr2'],
                      event['pos1'], event['pos2'], event['qgap'], event['rgap'],
                      event['a']['reverse'], event['b']['reverse'])
                if ek not in seen:
                    seen.add(ek); events.append(event)
                if len(events) > 2000:
                    return unresolved('structural_event_cap', alignments_scanned=scanned)
        molecules, ambiguous = bound_clusters(events, target, input_extent, gate)
        if ambiguous:
            return unresolved('multiple_incompatible_supported_hypotheses', alignments_scanned=scanned)
        count = len(molecules)
        local = max([count]+[len(d) for d in depth])
        fraction = count / max(1, local)
        ins_crosscheck = None
        if typ == 'INS':
            # Use the audited CIGAR identity helper, with its original input
            # anchors. It cannot select another allele to replace the output.
            from v13_CIGAR_hypothesis_identity import independent_evidence
            from v13_candidate_extent_contract import CIGAR_evidence_to_INS_recount
            ins_crosscheck = CIGAR_evidence_to_INS_recount(
                independent_evidence(bam, row, int(input_extent)), row, int(input_extent))
            gate()
            if not ins_crosscheck['available']:
                return unresolved('INS_identity_crosscheck_unavailable',
                                  INS_identity_crosscheck=ins_crosscheck, alignments_scanned=scanned)
            if ins_crosscheck.get('support', 0) and (abs(int(ins_crosscheck['start'])-target['start']) > 100
                    or not length_matches(abs(int(ins_crosscheck['svlen'])), target['svlen'])):
                return unresolved('INS_CIGAR_crosscheck_points_to_other_hypothesis',
                                  INS_identity_crosscheck=ins_crosscheck, alignments_scanned=scanned)
        return dict(base, status='RESOLVED', available=True, support=count,
                    local_depth=local, support_fraction=fraction,
                    molecule_IDs=[m['rid'] for m in molecules],
                    actual_molecule_events=molecules,
                    endpoint_depth_molecule_IDs=[sorted(d) for d in depth],
                    molecule_IDs_SHA256=digest_object([m['rid'] for m in molecules]),
                    sources=dict(collections.Counter(str(m['source']) for m in molecules)),
                    alignments_scanned=scanned, complete_within_declared_caps=True,
                    malformed_SA=malformed, INS_identity_crosscheck=ins_crosscheck,
                    emitted_by_fixed_policy=count >= 2 and fraction+1e-6 >= .15,
                    legacy_one_support_would_pass=count >= 1 and fraction+1e-6 >= .15 and local <= 5)
    except TimeoutError:
        return unresolved('hypothesis_wall_budget', alignments_scanned=scanned)


def verify_receipt(receipt, row, target, input_extent):
    """Independent arithmetic/identity verification before reuse across arms."""
    if (receipt['hypothesis_identity'] != identity(row['v13_relation_key'], target, input_extent)
            or receipt['candidate_key'] != row['v13_relation_key']
            or receipt['target_original_geometry'] != target
            or receipt['truth_used'] or receipt['geometry_changed']
            or receipt['neural_probabilities_or_labels_changed']
            or receipt['policy_SHA256'] != digest_object(POLICY)):
        raise RuntimeError('Same original key/type/position/length/policy identity required')
    if not receipt['available']:
        if receipt['status'] != 'UNRESOLVED' or receipt['emitted_by_fixed_policy']:
            raise RuntimeError('Unknown is never a fabricated NONE or supported call')
        return
    ids = receipt['molecule_IDs']
    members = receipt['actual_molecule_events']
    depth_ids = receipt['endpoint_depth_molecule_IDs']
    if (ids != sorted(set(ids)) or ids != [m['rid'] for m in members]
            or len(ids) != receipt['support'] or digest_object(ids) != receipt['molecule_IDs_SHA256']
            or receipt['local_depth'] < len(ids)
            or any(d != sorted(set(d)) for d in depth_ids)
            or receipt['local_depth'] != max([len(ids)]+[len(d) for d in depth_ids])
            or abs(receipt['support_fraction']-len(ids)/max(1, receipt['local_depth'])) > 1e-10):
        raise RuntimeError('Actual unique molecule identity and independent fraction arithmetic')
    for m in members:
        physical = m['physical_event']
        reconstructed = event_geometry(physical, target['svtype'], target)
        if (str(physical['rid']) != m['rid'] or int(physical['source']) != m['source']
                or reconstructed is None or any(reconstructed[k] != m[k] for k in reconstructed)):
            raise RuntimeError('Actual saved CIGAR/SA segment geometry and molecule identity')
        if m['MAPQ'] < 20 or not compatible(m, target, target['svtype']):
            raise RuntimeError('Every molecule supports the fixed original geometry')
        if target['svtype'] in ('DUP', 'INV', 'BND') and m['source'] != 2:
            raise RuntimeError('Rare support must be actual type-correct SA, never DI counts')
        if target['svtype'] == 'INS' and not length_matches(m['svlen'], input_extent):
            raise RuntimeError('INS molecule belongs to the fixed input allele')
    expected = len(ids) >= 2 and receipt['support_fraction']+1e-6 >= .15
    if receipt['emitted_by_fixed_policy'] != expected:
        raise RuntimeError('Locked support2/fraction.15 policy')
