"""Recover paired DUP/INV anchors from same-read BAM events, without truth.

The caller supplies its neural type. This module only proposes coordinates;
it never assigns labels, predicts a type, or rejects an event on missing SA.
"""
from __future__ import annotations
import collections, math
import numpy as np

def paired_geometry(events, row, predicted_type, min_support=2, radius=500, cluster_radius=100):
    if predicted_type not in {'INV','DUP'}:
        return {'applied':False,'reason':'type_not_supported'}
    chrom=str(row['chrom']);anchors=[int(row['candidate_start']),int(row['candidate_end'])]
    hypotheses=[];seen=set()
    for e in events:
        if e['source']!=2 or e['chr1']!=chrom or e['chr2']!=chrom:continue
        a,b=e['a'],e['b']
        if not e['qlen_agree'] or min(a['mapq'],b['mapq'])<20:continue
        if min(a['qspan'],b['qspan'])<50:continue
        if abs(e['qgap'])>min(1000,max(100,.2*a['qlen'])):continue
        if predicted_type=='INV' and a['reverse']==b['reverse']:continue
        if predicted_type=='DUP' and (a['reverse']!=b['reverse'] or e['rgap']>=-50):continue
        start,end=sorted([int(e['pos1']),int(e['pos2'])])
        if end-start<50:continue
        distance=min(abs(x-y) for x in [start,end] for y in anchors)
        if distance>radius:continue
        key=(e['rid'],start,end)
        if key in seen:continue
        seen.add(key);hypotheses.append((start,end,str(e['rid']),distance))
    if not hypotheses:return {'applied':False,'reason':'no_compatible_same_read_pair'}
    # Greedy proximity clusters use actual bp, not rounded bins. Deduplicate
    # molecules so primary/supplementary or reciprocal SA cannot inflate support.
    clusters=[]
    for h in sorted(hypotheses):
        choices=[g for g in clusters if abs(h[0]-np.median([x[0] for x in g]))<=cluster_radius and abs(h[1]-np.median([x[1] for x in g]))<=cluster_radius]
        if choices:min(choices,key=lambda g:abs(h[0]-g[0][0])+abs(h[1]-g[0][1])).append(h)
        else:clusters.append([h])
    candidates=[]
    for g in clusters:
        by_read=collections.defaultdict(list)
        for h in g:by_read[h[2]].append(h)
        representatives=[min(v,key=lambda h:(h[3],h[0],h[1])) for v in by_read.values()]
        if len(representatives)<min_support:continue
        s=int(round(float(np.median([h[0] for h in representatives]))));e=int(round(float(np.median([h[1] for h in representatives]))))
        mad=max(float(np.median([abs(h[0]-s) for h in representatives])),float(np.median([abs(h[1]-e) for h in representatives])))
        if mad>cluster_radius:continue
        distance=min(abs(x-y) for x in [s,e] for y in anchors)
        candidates.append({'applied':True,'start':s,'end':e,'svlen':e-s,'unique_read_support':len(representatives),'position_mad':mad,'candidate_anchor_distance':distance,'source':'same_molecule_SA_geometry'})
    if not candidates:return {'applied':False,'reason':'insufficient_independent_pair_support'}
    return min(candidates,key=lambda g:(-g['unique_read_support'],g['candidate_anchor_distance'],g['position_mad'],g['start'],g['end']))

def collect_local_events(bam,row,read_events,radius=1024,record_cap=4000):
    alignments={};truncated=False
    for pos in dict.fromkeys([int(row['candidate_start']),int(row['candidate_end'])]):
        for n,read in enumerate(bam.fetch(str(row['chrom']),max(0,pos-radius),min(bam.get_reference_length(str(row['chrom'])),pos+radius+1))):
            if n>=record_cap:truncated=True;break
            if read.is_unmapped or read.is_secondary or read.is_duplicate or read.mapping_quality<10:continue
            alignments[(read.query_name,read.reference_start,read.is_reverse,read.is_supplementary)]=read
    if truncated:return [],False
    events=[]
    for read in alignments.values():events.extend(read_events(read)[0])
    return events,True
