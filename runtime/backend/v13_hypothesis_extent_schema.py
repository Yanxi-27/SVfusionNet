"""Prospective V13 schema: explicit BAM hypothesis extent in existing column22.

No extra dimension, new module or label-derived input. For INS, reference span
does not encode allele length. Column22 becomes log(proposed event extent);
other candidate types retain reference span. Unknown INS extent is zero.
Requires separately trained/validated weights; legacy checkpoints are unchanged.
"""
import numpy as np
SCHEMA='v13_relation_hypothesis_extent_v1'
RELATION_DIM=24
EXTENT_COLUMN=22
NORM=float(np.log1p(1000000))
def recover_INS_extent_from_cached_CIGAR(relation,pad):
    valid=(~pad)&(relation[:,0]>.5)&(relation[:,3]>.5)&(relation[:,10]<0)&(relation[:,18]+1e-6>=20/60)&(np.abs(relation[:,11])<=100/1024)
    vals=np.rint(np.expm1(np.abs(relation[valid,10].astype(np.float64))*NORM)).astype(np.int64)
    vals=vals[vals>=30]
    if len(vals)<2:return 0,0
    match=np.minimum(vals[:,None],vals[None,:])/np.maximum(vals[:,None],vals[None,:])>=.7
    center=int(np.argmax(match.sum(1)));selected=vals[match[center]]
    if len(selected)<2:return 0,0
    return int(round(float(np.median(selected)))),len(selected)
def transform_extent_column(relations,padding_mask,extents,INS_prior):
    if relations.ndim!=3 or relations.shape[1:]!=(64,24) or padding_mask.shape!=relations.shape[:2] or padding_mask.dtype!=bool:raise ValueError('64x24 relation schema')
    extents=np.asarray(extents,np.float64);INS_prior=np.asarray(INS_prior,bool)
    if extents.shape!=(len(relations),) or INS_prior.shape!=extents.shape or not np.isfinite(extents).all() or np.any(extents<0):raise ValueError('Explicit truth-free nonnegative extent per candidate')
    result=relations.copy();value=(np.log1p(extents)/NORM).astype(result.dtype)
    idx=np.flatnonzero(INS_prior)
    for i in idx:result[i,~padding_mask[i],EXTENT_COLUMN]=value[i]
    if not np.isfinite(result).all():raise ValueError('Nonfinite relation')
    return result
