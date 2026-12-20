"""Decode fixed geometry and revised neural probabilities without BAM or CNN reruns."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/xlliu/SVFusionNet_code');sys.path.insert(0,'/home/xlliu/SVFusionNet_work/v13/code')
from svfusionnet.constants import IDX_TO_LABEL,LABEL_TO_IDX
from svfusionnet.data.vcf_utils import decode_prediction_to_record,deduplicate_records,write_vcf
from svfusionnet.inference.pipeline import _decode_binned_prediction,_type_aware_nms
from svfusionnet.inference.local_refinement import RefinementResult,refine_from_exact_evidence
from v13_score_policy import filter_after_nms

def refinement_from_meta(m,typ):
    pre=m.get('precomputed_refinement_v1',{}).get(typ)
    if pre is not None:return RefinementResult(svtype=str(pre['svtype']),start=int(pre['start']),end=int(pre['end']),
        svlen=None if pre['svlen'] is None else int(pre['svlen']),support=int(pre['support']),applied=bool(pre['applied']),source=str(pre['source']),position_mad=float(pre['position_mad']))
    return refine_from_exact_evidence(m.get('exact_evidence',[]),candidate_start=int(m['candidate_start']),candidate_end=int(m['candidate_end']),svtype=typ,min_support=2,min_mapq=10)

def decode_fixed_geometry(rows,probabilities,geometry,chain_geometry=False):
    if probabilities.shape!=(len(rows),6) or not np.isfinite(probabilities).all():raise RuntimeError('Invalid revised probabilities')
    if not np.allclose(probabilities.sum(1),1,atol=2e-6):raise RuntimeError('Probabilities do not sum to one')
    records=[]
    for i,m in enumerate(rows):
        p=probabilities[i];typ=IDX_TO_LABEL[int(p.argmax())];none=float(p[LABEL_TO_IDX['NONE']])
        if typ=='NONE' or none>=.5 or 1-none<.3:continue
        chains=m.get('chain_geometry',{}).get(typ,[]) if chain_geometry else []
        if typ=='BND' and not chains and (m.get('mate_chrom') is None or m.get('mate_pos') is None):continue
        ds,de,length,bpb,lenb=_decode_binned_prediction(geometry['bp_bin_logits'],geometry['len_bin_logits'],i,0,0,0,
            bp_residual=geometry['bp_residual'],len_residual=geometry['len_residual'])
        rec=decode_prediction_to_record(chrom=m['chrom'],candidate_start=int(m['candidate_start']),candidate_end=int(m['candidate_end']),
            predicted_svtype=typ,class_prob=float(p.max()),delta_start=ds,delta_end=de,svlen_pred=length,bp_from_bin=bpb,len_from_bin=lenb,
            support=float(m.get('support',0)),depth_mean=float(m.get('depth_mean',1)),gt_index=None,af_pred=None,
            orientation=m.get('orientation_pattern','.'),mate_chrom=m.get('mate_chrom'),mate_pos=m.get('mate_pos'),mate_orientation=m.get('mate_orientation'))
        refinement=refinement_from_meta(m,typ)
        if refinement.applied:
            if typ=='DEL':rec.start=int(refinement.start);rec.end=int(refinement.end);rec.svlen=-max(1,int(refinement.svlen))
            elif typ=='INS':rec.start=int(refinement.start);rec.end=rec.start+1;rec.svlen=max(1,int(refinement.svlen))
        if chains and (typ in {'DUP','INV','BND'} or not refinement.applied):
            import copy
            for pair in chains:
                recovered=copy.copy(rec);recovered.start=int(pair['start']);recovered.end=int(pair['end']);recovered.svlen=int(pair['svlen'])*(-1 if typ=='DEL' else 1);recovered.support=int(pair['unique_read_support'])
                if typ=='BND':
                    recovered.mate_chrom=pair['mate_chrom'];recovered.mate_pos=int(pair['mate_pos']);recovered.orientation=pair['orientation'];recovered.mate_orientation=pair['mate_orientation']
                records.append(recovered)
        else:records.append(rec)
    if not chain_geometry:return _type_aware_nms(deduplicate_records(records),cluster_window=500,use_soft_nms=True)
    bnd=[];other=[]
    for rec in records:(bnd if rec.svtype=='BND' else other).append(rec)
    groups={}
    for rec in bnd:
        key=(rec.chrom,rec.start,rec.mate_chrom,rec.mate_pos,rec.orientation,rec.mate_orientation)
        if key not in groups or rec.qual>groups[key].qual:groups[key]=rec
    # Reciprocal candidates refer to the same adjacency; canonicalize endpoint
    # sides before duplicate merging. Keep both independently supported joins.
    canonical={}
    for rec in groups.values():
        key=tuple(sorted([(rec.chrom,rec.start,rec.orientation),(rec.mate_chrom,rec.mate_pos,rec.mate_orientation)]))
        if key not in canonical or rec.qual>canonical[key].qual:canonical[key]=rec
    return _type_aware_nms(deduplicate_records(other),cluster_window=500,use_soft_nms=True)+list(canonical.values())

def write_selected(records,out,qual,reference,sample='HG00733',types=None):
    selected=filter_after_nms(records,qual)
    if types is not None:selected=[r for r in selected if r.svtype in types]
    out=Path(out)
    if out.exists():raise RuntimeError('VCF exists; no overwrite')
    import pysam
    with pysam.FastaFile(reference) as fa:order={c:i for i,c in enumerate(fa.references)}
    selected=sorted(selected,key=lambda r:(order[r.chrom],r.start,r.end,r.svtype))
    write_vcf(selected,str(out),reference_fasta=reference,sample_name=sample)
    return len(selected)
