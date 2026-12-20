"""Finite NMS guard proposal. Review only; never installs a caller policy.

Two independently verified hypotheses must not be declared one INS solely
because their reference endpoints are close. An unscanned low-QUAL record
must not demote a verified Q30 hypothesis. Unknown remains unknown.
"""
import math
import statistics


def ratio(a, b):
    a, b = abs(float(a)), abs(float(b))
    return min(a, b) / max(a, b) if a and b else 0.0


def evidence(q):
    if q is None:
        return dict(verified=False, reason='no_saved_physical_scan')
    target = q['target_original_geometry']
    if not (q['available'] and q['emitted_by_fixed_policy']):
        return dict(verified=False, reason=q.get('reason', 'fixed_support_gate_withheld'))
    ids, members = q['molecule_IDs'], q['actual_molecule_events']
    if (ids != sorted(set(ids)) or sorted(m['rid'] for m in members) != ids
            or len(ids) != q['support'] or len(ids) < 2
            or q['local_depth'] < len(ids)
            or abs(q['support_fraction'] - len(ids) / max(1, q['local_depth'])) > 1e-10
            or q['support_fraction'] + 1e-6 < .15):
        raise ValueError('Actual unique support2/fraction identity')
    complete = (q.get('complete_within_declared_caps') is True
                or q.get('every_competing_component_and_all_member_events_previously_independently_audited') is True)
    if not complete:
        return dict(verified=False, reason='incomplete_saved_physical_inventory')
    out = dict(verified=True, reason='unchanged_independently_audited_fixed_support',
               target=target, support=len(ids), molecule_IDs=ids,
               complete_inventory_reused=True)
    if target['svtype'] != 'INS':
        return out
    lengths, signatures = [], []
    for member in members:
        physical = member['physical_event']
        if (physical['rid'] != member['rid'] or physical['chr1'] != target['chrom']
                or physical['chr2'] != target['chrom']
                or min(physical['a']['mapq'], physical['b']['mapq']) < 20):
            raise ValueError('Saved physical queryname/chromosome/MAPQ identity')
        # This proposal handles only actual CIGAR INS members. SA alternatives
        # remain under the original policy; no event is reconstructed here.
        if int(physical['source']) != 0 or int(physical['rgap']) != 0:
            return dict(verified=False, reason='non_CIGAR_INS_outside_finite_proposal')
        length = int(physical['qgap'])
        if length != member['svlen'] or length < 50:
            raise ValueError('Physical query insertion length independent of output')
        if abs(member['start'] - target['start']) > 100 or ratio(length, target['svlen']) < .7:
            raise ValueError('Every actual event bound to unchanged target100/ratio.7')
        lengths.append(length)
        signatures.append((member['rid'], physical['chr1'], int(physical['pos1']), length))
    measured = int(round(statistics.median(lengths)))
    if any(ratio(length, measured) < .7 for length in lengths):
        return dict(verified=False, reason='whole_support_set_length_incompatible')
    out.update(measured_INS_length=measured, exact_event_signatures=signatures)
    return out


def protect_INS_dedup(pair, loser_evidence, winner_evidence):
    a, b = pair['loser'], pair['direct_winner']
    valid = (a['geometry']['svtype'] == b['geometry']['svtype'] == 'INS'
             and a['initial_QUAL'] >= 30 and b['initial_QUAL'] >= 30
             and loser_evidence['verified'] and winner_evidence['verified'])
    if not valid:
        return False
    # Same querynames can contain two nearby insertions. Require actual event
    # identities and both independently measured lengths; never select a subset.
    shared = set(map(tuple, loser_evidence['exact_event_signatures'])) & set(map(tuple, winner_evidence['exact_event_signatures']))
    return (ratio(a['geometry']['svlen'], b['geometry']['svlen']) < .7
            and ratio(loser_evidence['measured_INS_length'], winner_evidence['measured_INS_length']) < .7
            and not shared)


def protect_from_unscanned_weak_suppressor(pair, affected_evidence, suppressor_decision):
    affected, suppressor = pair['affected'], pair['suppressor']
    return (affected['initial_QUAL'] >= 30 and affected_evidence['verified']
            and suppressor_decision is not None
            and suppressor_decision['status'] == 'below_physical_scan_Q15'
            and math.isfinite(suppressor['initial_QUAL']) and suppressor['initial_QUAL'] < 15
            and not suppressor['support_available_and_emitted'])


FROZEN_DIFFERENCE = {
    'dedup': 'Only complete physically verified Q30 CIGAR INS pairs with output and independently measured length ratios below .7 and no shared exact event would bypass endpoint-only dedup.',
    'soft_NMS': 'Only an explicitly unscanned below-Q15 suppressor would be prevented from changing a complete physically verified Q30 hypothesis.',
    'unchanged': 'Original probabilities, raw input, geometry, QUAL formula, support2/.15/MAPQ20/SV50/target100/ratio.7, all other NMS interactions and unknown refusals.',
    'not_claimed': 'Distinct biological alleles, recoverable TP, real FP, actual precision/recall improvement, model adoption.',
    'application_status': 'REVIEW_ONLY_NO_CALLER_OR_POLICY_APPLIED'
}
