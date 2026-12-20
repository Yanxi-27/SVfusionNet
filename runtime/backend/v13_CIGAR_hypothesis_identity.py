"""Minimal fallback for invalid cross-anchor CIGAR median; no truth inputs."""
import collections,time
import numpy as np
from audit_v13_TRAIN_extent_CIGAR_molecules import independent_evidence as original_evidence
from v13_candidate_extent_contract import CIGAR_evidence_to_INS_recount
def anchored_evidence(bam, row, extent):
    """Select only clusters compatible with the fixed BAM-derived hypothesis."""
    if extent < 30: return {'available': False, 'reason': 'unknown_BAM_extent'}
    chrom = row['chrom']; anchor = int(row['candidate_start'])
    if chrom not in bam.references: return {'available': False, 'reason': 'absent_contig'}
    anchors = list(dict.fromkeys([anchor, int(row['candidate_end'])]))
    anchors = [a for a in anchors if 0 <= a < bam.get_reference_length(chrom)]
    started = time.monotonic(); reads = {}; depth = [set() for a in anchors]; scanned = 0
    for point in anchors:
        for n, read in enumerate(bam.fetch(chrom, max(0, point-128), min(bam.get_reference_length(chrom), point+129))):
            scanned += 1
            if n >= 4000: return {'available': False, 'reason': 'record_cap', 'alignments_scanned': scanned}
            if time.monotonic()-started > 5: return {'available': False, 'reason': 'locus_wall_budget', 'alignments_scanned': scanned}
            if read.is_unmapped or read.is_secondary or read.is_duplicate or read.mapping_quality < 20: continue
            reads[(read.query_name, read.reference_start, read.is_reverse, read.is_supplementary)] = read
            for j, a in enumerate(anchors):
                if read.reference_start <= a < read.reference_end: depth[j].add(read.query_name)
    events = {}; malformed = 0
    for read in reads.values():
        # The audited extent vector was derived from CIGAR INS signatures.
        # Directly inspect those same physical signatures; SA is not needed to
        # prove that two distinct molecule IDs support that CIGAR hypothesis.
        cursor = int(read.reference_start)
        for op, length in read.cigartuples or []:
            if op == 1 and length >= 30 and anchors and min(abs(cursor-p) for p in anchors) <= 100:
                events[(read.query_name, cursor, length)] = {'read':read.query_name,'pos':cursor,'length':int(length),
                    'mapq':int(read.mapping_quality),'source':0,'reverse':bool(read.is_reverse)}
            if op in [0,2,3,7,8]:cursor += length
    if len(events) > 2000: return {'available': False, 'reason': 'complex_event_cap', 'alignments_scanned': scanned}
    all_events = list(events.values())
    compatible = [e for e in all_events if min(e['length'], extent)/max(e['length'], extent) >= .7]
    best = []; best_key = (-1, -1, -float('inf'))
    # A fallback cluster must remain near one physical anchor throughout.
    # Never average the two disjoint anchor neighborhoods into a middle event.
    for point in anchors:
        local_events=[e for e in compatible if abs(e['pos']-point)<=100]
        for seed in local_events:
            if time.monotonic()-started>5:return {'available':False,'reason':'locus_wall_budget','alignments_scanned':scanned}
            unique={}
            for e in local_events:
                if abs(e['pos']-seed['pos'])>100 or min(e['length'],seed['length'])/max(e['length'],seed['length'])<.7:continue
                if e['read'] not in unique or e['mapq']>unique[e['read']]['mapq']:unique[e['read']]=e
            cluster=list(unique.values())
            if not cluster:continue
            pos=int(round(float(np.median([e['pos'] for e in cluster]))))
            size=int(round(float(np.median([e['length'] for e in cluster]))))
            if abs(pos-point)>100 or min(size,extent)/max(size,extent)<.7:raise RuntimeError('Anchored cluster invariant')
            key=(len(cluster),sum(e['mapq'] for e in cluster),-abs(pos-point))
            if key>best_key:best=cluster;best_key=key
    support = len(best); local = max([support]+[len(d) for d in depth]); fraction = support/max(1, local)
    out = {'available': True, 'support_unique_molecules': support, 'local_depth': local, 'support_fraction': fraction,
        'raw_unique_molecules': len({e['read'] for e in all_events}), 'raw_event_count': len(all_events),
        'compatible_event_count': len(compatible), 'alignments_scanned': scanned, 'SA_parsing': 'not_required_for_CIGAR_only_extent_audit',
        'independent_of_supervised_geometry': True, 'extent_used': int(extent),
        'sufficient_independent_support': support >= 2 and fraction+1e-6 >= .15}
    if best:
        pos = int(round(float(np.median([e['pos'] for e in best]))))
        length = int(round(float(np.median([e['length'] for e in best]))))
        out.update({'BAM_cluster_start': pos, 'BAM_cluster_extent': length,
            'position_MAD': float(np.median([abs(e['pos']-pos) for e in best])),
            'length_MAD': float(np.median([abs(e['length']-length) for e in best])),
            'source_counts': dict(collections.Counter(str(e['source']) for e in best)),
            'strand_counts': [sum(not e['reverse'] for e in best), sum(e['reverse'] for e in best)]})
    return out

def independent_evidence(bam,row,extent):
    q=original_evidence(bam,row,extent)
    if not q.get('available',False) or not q.get('support_unique_molecules',0):return q
    anchors=[int(row['candidate_start']),int(row['candidate_end'])]
    pos=int(q['BAM_cluster_start']);length=int(q['BAM_cluster_extent'])
    if min(abs(pos-a) for a in anchors)<=100 and min(length,extent)/max(length,extent)>=.7:
        CIGAR_evidence_to_INS_recount(q,row,extent);return q
    repaired=anchored_evidence(bam,row,extent)
    repaired['cross_anchor_median_identity_fallback']=True
    if repaired.get('available',False) and repaired.get('support_unique_molecules',0):CIGAR_evidence_to_INS_recount(repaired,row,extent)
    return repaired
