"""Truth-free identity contract for an independently scored INS hypothesis.

Legacy (candidate key, SVTYPE) support caches alone are insufficient when a
candidate has acquired an explicit allele extent. Only geometry-compatible
evidence can be reused; otherwise recount the fixed hypothesis independently.
This module neither reads training targets nor chooses a model threshold.
"""
import hashlib,json,math
from v13_hypothesis_extent_schema import SCHEMA

def hypothesis_identity(candidate_key, svtype, extent):
    if not isinstance(candidate_key,str) or len(candidate_key)!=64:raise ValueError('Unique source candidate key required')
    if svtype not in ['DEL','INS','DUP','INV','BND']:raise ValueError('SV type')
    if not math.isfinite(float(extent)) or int(extent)<0:raise ValueError('BAM-derived nonnegative extent')
    payload={'candidate_key':candidate_key,'type':svtype,'BAM_extent':int(extent),'schema':SCHEMA}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def INS_recount_matches_input(recount, row, extent, position_tolerance=100, minimum_length_ratio=.7):
    """A cache can refine only the allele that the neural input represents."""
    if extent<30 or not recount.get('available',False):return False
    if not all(k in recount for k in ['start','svlen','support','local_depth','support_fraction']):return False
    length=abs(int(recount['svlen']))
    if length<30 or min(length,extent)/max(length,extent)<minimum_length_ratio:return False
    anchors=[int(row['candidate_start']),int(row['candidate_end'])]
    if min(abs(int(recount['start'])-a) for a in anchors)>position_tolerance:return False
    values=[recount[k] for k in ['support','local_depth','support_fraction']]
    if not all(math.isfinite(float(v)) for v in values) or min(values)<0:return False
    if int(recount['support'])>int(recount['local_depth']):return False
    return abs(float(recount['support_fraction'])-int(recount['support'])/max(1,int(recount['local_depth'])))<=1e-5

def CIGAR_evidence_to_INS_recount(evidence, row, extent):
    """Convert physical evidence without inheriting another candidate's score."""
    key=hypothesis_identity(row['v13_relation_key'],'INS',extent)
    out={'available':bool(evidence['available']),'hypothesis_identity':key,'extent_schema':SCHEMA,
         'input_BAM_extent':int(extent),'support_source':'independent_CIGAR_molecules',
         'neural_score_inherited':False,'truth_used':False}
    if not evidence['available']:
        out['reason']=evidence['reason'];return out
    out.update({'support':int(evidence['support_unique_molecules']),'local_depth':int(evidence['local_depth']),
        'support_fraction':float(evidence['support_fraction']), 'alignments_scanned':int(evidence['alignments_scanned'])})
    if 'BAM_cluster_start' in evidence:
        start=int(evidence['BAM_cluster_start'])
        out.update(start=start,end=start+1,svlen=int(evidence['BAM_cluster_extent']),
                   position_MAD=float(evidence['position_MAD']),length_MAD=float(evidence['length_MAD']))
        if not INS_recount_matches_input(out,row,extent):raise RuntimeError('Input versus output hypothesis identity')
    elif out['support']!=0:raise RuntimeError('Supported allele requires physical geometry')
    return out
