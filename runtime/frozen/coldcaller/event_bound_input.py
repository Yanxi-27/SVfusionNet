"""Bind one source-selected complete operation cohort to existing model inputs.

No new feature dimension, extent-column substitution, sequence model, or truth.
Image summaries and relation rows identify actual CIGAR operations. Positional
tokens remain the original builder's full local sequence/alignment statistics.
"""
import ast,collections,copy,hashlib,inspect,math

POLICY=dict(version='source_complete_operation_real_input_v1',apply_to='all_source_geometry_changed_candidates',
            relation_capacity=64,read_capacity_per_endpoint=64,model_weights_frozen=True,
            unknown='unchanged_geometry_control_with_original_input',class_disagreement='reject_bound_hypothesis',
            extent='recover_from_actually_encoded_source_CIGAR_rows',feature_schema_unchanged=True)
class Unknown(Exception):pass

def key(e):
 return(e['rid'],e['source'],e['chr1'],e['chr2'],e['pos1'],e['pos2'],e['qgap'],e['rgap'],e['a']['reverse'],e['b']['reverse'])

def required_keys(choice):
 result=set()
 for e in choice['operations']:
  ins=e['svtype']=='INS';rev=e['reverse']
  result.add((e['rid'],0 if ins else 1,e['chrom'],e['chrom'],e['start'],e['start']if ins else e['end'],e['svlen']if ins else 0,0 if ins else e['svlen'],rev,rev))
 if len(result)!=len(choice['source_molecules']):raise Unknown('source_cohort_not_one_operation_per_molecule')
 return result

def select_relations(ordered,chosen,remaining,capacity,required):
 if len(ordered)>2000:raise Unknown('binding_relation_event_cap2000')
 by={key(e):e for e in ordered};missing=set(required)-by.keys()
 if missing:raise Unknown('source_event_absent_from_real_relation_inventory')
 if len(required)>capacity:raise Unknown('complete_source_exceeds_relation_capacity64')
 targets=[by[k]for k in sorted(required)];rest=[e for e in chosen+remaining if key(e)not in required]
 return(targets+rest)[:capacity]

def slot_plan(existing,required,capacity=64):
 """Keep every required alignment once in each endpoint; preserve other slots."""
 if len(required)>capacity:raise Unknown('complete_source_exceeds_endpoint_capacity64')
 plan=dict(existing);counts=collections.Counter(plan.values());missing=sorted(set(required)-set(plan.values()));options=[]
 for i in reversed(range(capacity)):
  h=plan.get(i)
  if h in required and counts[h]<=1:continue
  options.append((0 if h is None else 1 if counts[h]>1 else 2,-i,i))
  if h is not None:counts[h]-=1
 options.sort()
 if len(missing)>len(options):raise Unknown('source_alignment_capacity_unknown')
 changes=[]
 for h,(_,_,i)in zip(missing,options):changes.append(dict(index=i,old=plan.get(i),new=h));plan[i]=h
 assert set(required)<=set(plan.values())
 return plan,changes

_extract=None
def bound_relations(bam,row,required):
 global _extract
 from v13_relation_features import extract_relations
 if _extract is None:
  tree=ast.parse(inspect.getsource(extract_relations));fn=tree.body[0];fn.name='source_bound_extract_relations'
  fn.args.kwonlyargs.append(ast.arg(arg='required_keys'));fn.args.kw_defaults.append(None)
  replaced=0
  for i,n in enumerate(fn.body):
   if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='chosen'for t in n.targets)and isinstance(n.value,ast.Subscript):
    fn.body[i]=ast.parse('chosen=select_relations(ordered,chosen,remaining,max_events,required_keys)').body[0];replaced+=1
  assert replaced==1
  ret=fn.body[-1];assert isinstance(ret,ast.Return)and isinstance(ret.value,ast.Dict)
  ret.value.keys.append(ast.Constant(value='bound_target_rows'));ret.value.values.append(ast.parse('[i for i,e in enumerate(chosen) if key(e) in required_keys]',mode='eval').body)
  ns=dict(extract_relations.__globals__,select_relations=select_relations,key=key)
  exec(compile(ast.fix_missing_locations(tree),'real_relation_extractor_bound_source_order','exec'),ns);_extract=ns[fn.name]
 z=_extract(bam,row,record_cap=4000,required_keys=required)
 if not z['available']:raise Unknown('bound_relation_scan_record_cap4000')
 if len(z['bound_target_rows'])!=len(required):raise Unknown('not_all_source_events_encoded_in_relations')
 return z

def matches(read,e):
 if read.query_name!=e['rid']or read.reference_start!=e['alignment_start']or read.reference_end!=e['alignment_end']or read.is_reverse!=e['reverse']or read.mapping_quality<20:return False
 ref=int(read.reference_start);query=0
 for i,(op,n)in enumerate(read.cigartuples or[]):
  if i==e['CIGAR_operation_index']:
   if op!=(1 if e['svtype']=='INS'else 2)or n!=e['svlen']or ref!=e['start']or query!=e['query_start']:return False
   if op==1:
    seq=read.query_sequence
    if seq is None or hashlib.sha256(seq[query:query+n].upper().encode()).hexdigest()!=e['inserted_sequence_SHA256']:return False
   return True
  if op in(0,2,3,7,8):ref+=n
  if op in(0,1,4,7,8):query+=n
 return False

def rebuild(bc,proposal,oldrow,choice,check=lambda:None):
 import numpy as np
 import own_input_helpers as oi,binding_helpers as bh
 from svfusionnet.data.feature_builder import FeatureBuilder,FeatureConfig
 from v13_HG00733_streaming_inputs_20261020 import enrich
 from v13_hypothesis_extent_schema import recover_INS_extent_from_cached_CIGAR
 t=choice['geometry'];oi.current_target=t;required=required_keys(choice)
 cfg=FeatureConfig(window_bp=2048,use_v7=True,max_reads=128,per_read_dim=22,pos_resolution=1024,per_pos_dim=18)
 d=dict(proposal,start=t['start'],end=t['end'],score=oldrow['candidate_score'],member_read_ids=choice['source_molecules'])
 cand=bc._candidate_from_dict(d);bounded=oi.BoundedBAM(bc._ALN);builder=oi.RecordedBuilder(cfg)
 try:image,tokens,meta=builder.build(bounded,bc._FASTA,cand)
 except oi.Withheld as e:raise Unknown(str(e))from e
 if t['svtype']=='INS':builder.selected[1]=builder.selected[0]
 small=FeatureBuilder(FeatureConfig(window_bp=2048,use_v7=True,max_reads=64,per_read_dim=22,pos_resolution=1024,per_pos_dim=18))
 changes=[];cert=[]
 for slot,anchor in enumerate((t['start'],t['start']if t['svtype']=='INS'else t['end'])):
  check();length=bc._ALN.get_reference_length(t['chrom']);lo=max(0,min(anchor-1024,length-2048));hi=min(length,lo+2048)
  reads=bounded.cache[(t['chrom'],lo,hi)];actual={};sam={}
  for r in reads:
   h=bh.digest(bh.record(r));s=r.to_string()
   if h in sam and sam[h]!=s:raise Unknown('alignment_digest_not_unique_for_feature_values')
   sam[h]=s;actual[h]=r
  need={}
  for e in choice['operations']:
   hits=[h for h,r in actual.items()if matches(r,e)]
   if len(hits)!=1:raise Unknown('selected_source_alignment_not_unique_in_endpoint')
   need[hits[0]]=e
  existing={i:bh.digest(v['record'])for i,v in enumerate(builder.selected[slot])}
  plan,changed=slot_plan(existing,need);changes.extend(dict(x,slot=slot)for x in changed)
  def feat(h):return small._build_read_features(None,t['chrom'],lo,hi,anchor=anchor,slot=slot,window_reads=[actual[h]])[0].copy()
  for i,h in existing.items():np.testing.assert_allclose(feat(h),image[slot*64+i],rtol=1e-6,atol=1e-6)
  for x in changed:image[slot*64+x['index']]=feat(x['new'])
  seen=set()
  for i,h in plan.items():
   if h not in need:continue
   e=need[h];right=e['start']if e['svtype']=='INS'else e['end'];sign=1 if e['svtype']=='INS'else -1
   image[slot*64+i,14:18]=np.asarray([(e['start']-anchor)/500,(right-anchor)/500,math.log1p(e['svlen']),sign],np.float32)
   v=image[slot*64+i];assert v[21]==1 and v[17]==sign
   assert abs(math.expm1(float(v[16]))-e['svlen'])<max(.02,e['svlen']*2e-6)
   assert abs(float(v[14])*500+anchor-e['start'])<1e-3 and abs(float(v[15])*500+anchor-right)<1e-3
   seen.add(e['rid'])
  if seen!=set(choice['source_molecules']):raise Unknown('not_all_source_molecules_encoded_at_endpoint')
  cert.append(dict(slot=slot,source_molecule_count=len(seen),source_event_digests=choice['operation_digests'],complete=True))
 row=dict(oldrow,candidate_start=t['start'],candidate_end=t['end'],repeat_flag=meta.get('repeat_flag',0))
 enrich(bc._ALN,row);z=bound_relations(bc._ALN,row,required)
 mask=np.ones_like(z['padding_mask']);mask[z['bound_target_rows']]=False
 if t['svtype']=='INS':
  extent,n=recover_INS_extent_from_cached_CIGAR(z['relations'],mask)
  if n!=len(required)or extent<50 or min(extent,t['svlen'])/max(extent,t['svlen'])<.7:raise Unknown('encoded_complete_cohort_extent_not_target')
 else:extent=abs(t['end']-t['start'])
 coverage=np.asarray(bc._build_coverage_in_memory(cand,meta),np.float32)
 item=dict(image=image,tokens=tokens,coverage=coverage,relations=z['relations'],padding_mask=z['padding_mask'],available=z['available'])
 if not all(np.isfinite(item[k]).all()for k in('image','tokens','coverage','relations')):raise Unknown('nonfinite_bound_input')
 certificate=dict(status='BOUND',policy=POLICY,target=t,endpoint_certificates=cert,relation_source_events_encoded=len(required),relation_target_rows=z['bound_target_rows'],actual_encoded_extent=int(extent),read_replacements=changes,original_reference_tokens_recomputed=True,no_inserted_base_sequence_encoder_added=True,no_extent_column_overwrite=True,truth_used=False)
 return item,row,int(extent),certificate

_decode=None
def decode_bound(row,probabilities,geometry,choice,original_decode):
 global _decode
 types=('DEL','INS','DUP','INV','BND','NONE');typ=types[int(probabilities.argmax())]
 if typ!=choice['geometry']['svtype']:return[],dict(status='CLASS_REJECTED',predicted_type=typ)
 if _decode is None:
  tree=ast.parse(inspect.getsource(original_decode));fn=tree.body[0];assert isinstance(fn.body[-1],ast.Return)and isinstance(fn.body[-1].value,ast.ListComp)
  fn.name='decode_bound_before_size_filter';fn.body[-1].value=ast.Name(id='records',ctx=ast.Load());ns=original_decode.__globals__.copy()
  exec(compile(ast.fix_missing_locations(tree),'bound_original_decode_before_size_filter','exec'),ns);_decode=ns[fn.name]
 records=_decode(row,probabilities,geometry)
 if len(records)!=1:return[],dict(status='DECODE_REJECTED',count=len(records))
 r=copy.copy(records[0]);t=choice['geometry'];assert r.svtype==typ
 r.start=t['start'];r.end=t['end'];r.svlen=-t['svlen']if typ=='DEL'else t['svlen']
 return[r],dict(status='SAME_SOURCE_GEOMETRY',model_geometry_does_not_replace_selected_event=True)
