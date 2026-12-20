"""BAM-only geometry hypotheses for a supplied neural SV type.
No truth, label, caller pseudo-label, or supervised length is an input.
"""
from __future__ import annotations
import collections
import numpy as np
from v13_structural_geometry import paired_geometry

def chain_hypotheses(events,row,svtype,min_support=2,radius=500):
    if svtype in {'DUP','INV'}:
        r=paired_geometry(events,row,svtype,min_support=min_support,radius=radius)
        return [r] if r['applied'] else []
    if svtype not in {'DEL','INS','BND'}:return []
    chrom=str(row['chrom']);anchor=int(row['candidate_start']);other=int(row['candidate_end']);hyp=[]
    for ev in events:
        if ev['source']!=2 or not ev['qlen_agree']:continue
        a,b=ev['a'],ev['b']
        if min(a['mapq'],b['mapq'])<20 or min(a['qspan'],b['qspan'])<50:continue
        if svtype=='BND':
            if ev['chr1']==ev['chr2'] or abs(ev['qgap'])>min(1000,max(100,.2*a['qlen'])):continue
            alternatives=[(ev['chr1'],ev['pos1'],not a['reverse'],ev['chr2'],ev['pos2'],b['reverse']),
                          (ev['chr2'],ev['pos2'],b['reverse'],ev['chr1'],ev['pos1'],not a['reverse'])]
            for cc,p,forward,mc,mp,mforward in alternatives:
                if cc!=chrom or abs(p-anchor)>radius:continue
                if row.get('mate_chrom') and (mc!=row['mate_chrom'] or abs(mp-int(row['mate_pos']))>radius):continue
                # SA coordinates describe half-open boundaries. A right-side
                # VCF breakend anchors the final retained base before the boundary.
                vp=int(p)-(1 if forward else 0);vmp=int(mp)-(1 if mforward else 0)
                if vp<0 or vmp<0:continue
                hyp.append({'start':vp,'end':vp+1,'svlen':0,'mate_chrom':mc,'mate_pos':vmp,
                    'orientation':'FWD' if forward else 'REV','mate_orientation':'FWD' if mforward else 'REV','rid':ev['rid'],
                    'distance':abs(p-anchor),'key':(mc,bool(forward),bool(mforward))})
        else:
            if ev['chr1']!=chrom or ev['chr2']!=chrom or a['reverse']!=b['reverse']:continue
            if svtype=='DEL':
                if ev['rgap']-ev['qgap']<50 or abs(ev['qgap'])>1000:continue
                s,e=sorted([int(ev['pos1']),int(ev['pos2'])]);length=e-s
            else:
                if ev['qgap']<50 or ev['qgap']-ev['rgap']<50 or abs(ev['rgap'])>200:continue
                s=int(round((ev['pos1']+ev['pos2'])/2));e=s+1;length=int(ev['qgap']-ev['rgap'])
            distance=min(abs(x-y) for x in [s,e] for y in [anchor,other])
            if distance>radius or length<50:continue
            hyp.append({'start':s,'end':e,'svlen':length,'rid':ev['rid'],'distance':distance,'key':(svtype,)})
    groups=[]
    for h in sorted(hyp,key=lambda h:(h['key'],h['start'],h['end'],h['rid'])):
        choices=[g for g in groups if h['key']==g[0]['key'] and abs(h['start']-np.median([x['start'] for x in g]))<=100
                 and abs((h.get('mate_pos') if svtype=='BND' else h['end'])-np.median([x.get('mate_pos') if svtype=='BND' else x['end'] for x in g]))<=100
                 and (svtype!='INS' or min(h['svlen'],np.median([x['svlen'] for x in g]))/max(h['svlen'],np.median([x['svlen'] for x in g]))>=.7)]
        if choices:choices[0].append(h)
        else:groups.append([h])
    result=[]
    for g in groups:
        byread=collections.defaultdict(list)
        for h in g:byread[h['rid']].append(h)
        reps=[min(v,key=lambda h:(h['distance'],h['start'])) for v in byread.values()]
        if len(reps)<min_support:continue
        best=dict(min(reps,key=lambda h:(h['distance'],h['start'])));best.pop('rid');best.pop('key')
        for k in ['start','end','svlen']+(['mate_pos'] if svtype=='BND' else []):best[k]=int(round(float(np.median([h[k] for h in reps]))))
        if svtype in {'INS','BND'}:best['end']=best['start']+1
        best.update({'applied':True,'unique_read_support':len(reps),'source':'same_molecule_SA_geometry','candidate_anchor_distance':best.pop('distance')})
        result.append(best)
    result.sort(key=lambda h:(-h['unique_read_support'],h['candidate_anchor_distance'],h['start']))
    return result[:2] if svtype=='BND' else result[:1]
