import ast,collections,copy,hashlib,json,math,statistics,time,typing
from pathlib import Path
import numpy as np
def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def compatible(a, b):
    return abs(a['start'] - b['start']) <= 100 and min(a['svlen'], b['svlen']) / max(a['svlen'], b['svlen']) >= 0.7

def original_anchors(row):
    anchors = [int(row['candidate_start'])]
    if str(row.get('svtype_prior')).upper() != 'INS':
        if row.get('mate_chrom') is not None and row.get('mate_pos') is not None:
            if row['mate_chrom'] == row['chrom']:
                anchors.append(int(row['mate_pos']))
        else:
            anchors.append(int(row['candidate_end']))
    return sorted(set(anchors))

def classify(events, depth_ids, anchors, target, prior, input_extent, event_geometry, safety=lambda: None, complete=True, reason=None):
    """Conservative components; never pick the strongest alternate allele.

    All MAPQ20/SV50 INS events within100 of original anchors enter clustering,
    before looking at output length. Pairwise incompatibility inside a connected
    component is explicit ambiguity, rather than a target-conditioned subset.
    """
    values = {}
    for e in events:
        safety()
        g = event_geometry(e, 'INS', target)
        if g is None or min((abs(g['start'] - p) for p in anchors)) > 100:
            continue
        k = (str(e['rid']), g['start'], g['svlen'], int(e['source']))
        values[k] = dict(g, rid=str(e['rid']), source=int(e['source']), physical_event=e, event_SHA256=digest(e))
    values = [values[k] for k in sorted(values)]
    neighbors = [set([i]) for i in range(len(values))]
    for i in range(len(values)):
        safety()
        for j in range(i + 1, len(values)):
            if compatible(values[i], values[j]):
                neighbors[i].add(j)
                neighbors[j].add(i)
    remaining = set(range(len(values)))
    components = []
    while remaining:
        seed = min(remaining)
        found = {seed}
        todo = [seed]
        while todo:
            safety()
            unseen = neighbors[todo.pop()] - found
            found.update(unseen)
            todo.extend(sorted(unseen))
        remaining -= found
        vs = [values[i] for i in sorted(found)]
        pairwise = all((found <= neighbors[i] for i in found))
        byrid = collections.defaultdict(list)
        for x in vs:
            byrid[x['rid']].append(x)
        selected = [sorted(byrid[r], key=lambda x: (x['source'], x['start'], x['svlen'], x['event_SHA256']))[0] for r in sorted(byrid)]
        geometry = {'start': int(round(statistics.median((x['start'] for x in selected)))), 'svlen': int(round(statistics.median((x['svlen'] for x in selected))))}
        count = len(byrid)
        local = max([count] + [len(set(d)) for d in depth_ids])
        components.append({'geometry': geometry, 'support': count, 'local_depth': local, 'fraction': count / max(1, local), 'molecule_IDs': sorted(byrid), 'molecule_IDs_SHA256': digest(sorted(byrid)), 'all_real_events': vs, 'canonical_real_event_per_molecule': selected, 'all_member_geometry_pairwise_compatible': pairwise, 'matches_frozen_target': compatible(geometry, target), 'matches_original_input_extent': int(input_extent) >= 50 and min(geometry['svlen'], int(input_extent)) / max(geometry['svlen'], int(input_extent)) >= 0.7, 'passes_support2_fraction015': count >= 2 and count / max(1, local) + 1e-06 >= 0.15})
    supported = [c for c in components if c['support'] >= 2]
    target_near_original = min((abs(target['start'] - p) for p in anchors)) <= 100
    status = 'UNRESOLVED'
    observed = None
    if not complete:
        reason = reason or 'capped_or_incomplete_original_anchor_inventory'
    elif not target_near_original:
        reason = 'frozen_refinement_outside_original_anchor100_not_same_event'
    elif any((not c['all_member_geometry_pairwise_compatible'] for c in supported)):
        reason = 'nontransitive_compatible_bridge_or_multi_event_ambiguity'
    elif len(supported) > 1:
        reason = 'multiple_incompatible_supported_original_anchor_clusters'
    elif not supported:
        reason = 'no_support2_original_anchor_cluster'
    elif not supported[0]['passes_support2_fraction015']:
        reason = 'original_anchor_unique_cluster_fraction_below015'
    elif not supported[0]['matches_frozen_target']:
        reason = 'unique_original_anchor_cluster_does_not_match_frozen_target'
    else:
        observed = supported[0]
        status = 'OBSERVED_UNIQUE_ANCHOR_BOUND_INS_CLUSTER'
        if prior != 'INS':
            reason = 'non_INS_prior_reference_span_is_not_original_INS_allele_extent'
        elif int(input_extent) < 50:
            reason = 'original_INS_cached_extent_missing_or_belowSV50'
        elif not observed['matches_original_input_extent']:
            reason = 'original_INS_cached_extent_conflicts_with_observed_unique_cluster'
        else:
            status = 'ORIGINAL_INS_INPUT_AND_FROZEN_TARGET_PHYSICALLY_COMPATIBLE'
            reason = 'fixed_original_INS_extent_and_target_match_unique_observed_molecules'
    return {'diagnostic_status': status, 'reason': reason, 'all_original_anchor_INS_components': components, 'original_anchor_INS_event_count': len(values), 'complete_anchor_inventory': complete, 'original_input_allele_identity_resolved': status == 'ORIGINAL_INS_INPUT_AND_FROZEN_TARGET_PHYSICALLY_COMPATIBLE', 'frozen_target_near_original_anchor100': target_near_original, 'caller_output_released': False, 'extent_changed': False, 'probabilities_or_labels_changed': False}
def bounded_inventory(row, anchors, bam, rt, read_events):
    started = time.monotonic()
    depth = [set() for _ in anchors]
    reads = {}
    events = []
    seen = set()
    scanned = 0
    bad = 0
    complete = True
    reason = None
    sites = []

    def gate():
        rt.check()
        if time.monotonic() - started > 5:
            raise TimeoutError('fixed_key_wall5s')
    try:
        for pos in anchors:
            gate()
            if row['chrom'] not in bam.references or not 0 <= pos < bam.get_reference_length(row['chrom']):
                complete = False
                reason = 'original_anchor_absent_or_out_of_bounds'
                break
            start, end = (max(0, pos - 128), min(bam.get_reference_length(row['chrom']), pos + 129))
            sites.append(dict(chrom=row['chrom'], start=start, end=end, original_anchor=pos))
            for n, read in enumerate(bam.fetch(row['chrom'], start, end)):
                scanned += 1
                gate()
                if n >= 4000:
                    complete = False
                    reason = 'per_original_anchor_alignment_cap'
                    break
                if read.is_unmapped or read.is_secondary or read.is_duplicate or (read.mapping_quality < 20):
                    continue
                if not read.query_name:
                    raise RuntimeError('Actual query-name molecule ID required')
                rec = dict(read_id=str(read.query_name), chrom=read.reference_name, reference_start=int(read.reference_start), reference_end=int(read.reference_end), flag=int(read.flag), MAPQ=int(read.mapping_quality), CIGAR=[[int(op), int(n)] for op, n in read.cigartuples or []], SA=str(read.get_tag('SA')) if read.has_tag('SA') else None)
                key = digest(rec)
                for di, a in enumerate(anchors):
                    if read.reference_start <= a < read.reference_end:
                        depth[di].add(str(read.query_name))
                if key in reads:
                    continue
                reads[key] = rec
                found, malformed = read_events(read)
                bad += malformed
                for event in found:
                    h = digest(event)
                    if h in seen:
                        continue
                    seen.add(h)
                    events.append(event)
                    if len(events) > 2000:
                        complete = False
                        reason = 'structural_event_cap'
                        break
                if not complete:
                    break
            if not complete:
                break
        if bad:
            complete = False
            reason = 'malformed_SA_prevents_complete_competing_event_inventory'
    except TimeoutError:
        complete = False
        reason = 'fixed_key_wall5s'
    return (dict(query_windows=sites, alignment_records=list(reads.values()), all_structural_physical_events=events, endpoint_depth_molecule_IDs=[sorted(x) for x in depth], alignments_scanned=scanned, malformed_SA=bad, elapsed_seconds=time.monotonic() - started, complete_anchor_inventory=complete, incomplete_reason=reason), started, gate)
