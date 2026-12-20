"""Portable fresh-evidence caller integration; reproduction must be measured, never assumed."""
import ast,collections,copy,gzip,hashlib,json,math,os,statistics,sys,time,traceback,typing
from pathlib import Path
B=Path(__file__).parent;sys.path.insert(0,str(B))
V=Path('/home/xlliu/SVFusionNet_work/v13')
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def qual(p):return -10*math.log10(1-min(max(float(max(p)),1e-6),1-1e-6))

def type_scoped_evidence(bam,row,target,extent,rt):
 from v13_quality_fixed_typed_molecules_week_20261009 import evidence,verify_receipt,event_geometry,length_matches
 q=evidence(bam,row,target,extent,rt.check);verify_receipt(q,row,target,extent)
 if target['svtype']!='INS'or row['svtype_prior']=='INS'or q['available']or q.get('reason')!='original_INS_input_extent_unknown_or_other_allele':return q
 import anchor_inventory as ai
 from v13_relation_features import read_events
 anchors=ai.original_anchors(row);iv,_,gate=ai.bounded_inventory(row,anchors,bam,rt,read_events)
 analysis=ai.classify(iv['all_structural_physical_events'],iv['endpoint_depth_molecule_IDs'],anchors,target,row['svtype_prior'],extent,event_geometry,gate,iv['complete_anchor_inventory'],iv['incomplete_reason'])
 q['fresh_type_scoped_review']=dict(status=analysis['diagnostic_status'],reason=analysis['reason'])
 if analysis['diagnostic_status']!='OBSERVED_UNIQUE_ANCHOR_BOUND_INS_CLUSTER':return q
 supported=[c for c in analysis['all_original_anchor_INS_components']if c['support']>=2];assert len(supported)==1
 c=supported[0];members=c['canonical_real_event_per_molecule'];measured=c['geometry']['svlen']
 if not all(min(abs(m['start']-p)for p in anchors)<=100 and ai.compatible(m,target)and length_matches(m['svlen'],measured)for m in c['all_real_events']):return q
 for m in members:m['MAPQ']=min(m['physical_event']['a']['mapq'],m['physical_event']['b']['mapq'])
 assert len(members)==len(c['molecule_IDs'])==c['support']and c['fraction']+1e-6>=.15
 return dict(q,status='RESOLVED',available=True,emitted_by_fixed_policy=True,reason='fresh_non_INS_prior_type_scoped_identity',support=c['support'],local_depth=c['local_depth'],support_fraction=c['fraction'],molecule_IDs=c['molecule_IDs'],molecule_IDs_SHA256=c['molecule_IDs_SHA256'],actual_molecule_events=members,endpoint_depth_molecule_IDs=iv['endpoint_depth_molecule_IDs'],complete_within_declared_caps=True,all_component_events_checked_before_target=True,type_scoped_measured_extent=measured,alignments_scanned=iv['alignments_scanned'],malformed_SA=iv['malformed_SA'],input_extent=extent)

def compile_nms(payload,fa,operations):
 import numpy as np
 from v13_NMS_finite_guard_snapshot_adapter_review_only_20261009 import compile_guarded_functions,protect_merge,protect_score
 from observed_certificate import certificate,independent_certificate
 dd,ss=compile_guarded_functions(payload);cached={}
 def del_protect(a,b):
  if a.svtype!='DEL'or b.svtype!='DEL'or min(a._nms_initial_QUAL,b._nms_initial_QUAL)<30:return False
  pair=tuple(sorted((a.id,b.id)))
  if pair in cached:return cached[pair]
  cached[pair]=False;qa,qb=a._fresh_q,b._fresh_q;ca,cb=certificate(qa),certificate(qb)
  if not ca or not cb:return False
  assert ca==independent_certificate(qa)and cb==independent_certificate(qb)
  if set(ca['events'])&set(cb['events'])or a.chrom!=b.chrom:return False
  ea,eb=qa['actual_molecule_events'],qb['actual_molecule_events']
  if not all(abs(x['physical_event']['pos1']-y['physical_event']['pos1'])>100 and abs(x['physical_event']['pos2']-y['physical_event']['pos2'])>100 for x in ea for y in eb):return False
  lo=min(m['physical_event']['pos1']for m in ea+eb);hi=max(m['physical_event']['pos2']for m in ea+eb)
  if not 0<hi-lo<=200000:return False
  seq=fa.fetch(a.chrom,lo,hi).upper();signatures=[]
  for members in(ea,eb):
   edits=set()
   for m in members:
    pe=m['physical_event'];x,y=pe['pos1']-lo,pe['pos2']-lo;assert 0<=x<y<=len(seq)and y-x==pe['rgap']==abs(m['svlen'])
    edits.add(hashlib.sha256((seq[:x]+seq[y:]).encode()).hexdigest())
   signatures.append(edits)
  answer=len(signatures[0])==len(signatures[1])==1 and signatures[0]!=signatures[1];cached[pair]=answer
  if answer:operations.append(dict(kind='fresh_complete_reference_disjoint_DEL',pair=list(pair)))
  return answer
 def merge(a,b):
  answer=protect_merge(a,b)or del_protect(a,b)
  if answer:operations.append(dict(kind='dedup_protection',affected=a.id,other=b.id))
  return answer
 def score(a,b):
  answer=protect_score(a,b)or del_protect(a,b)
  if answer:operations.append(dict(kind='soft_NMS_protection',affected=a.id,other=b.id))
  return answer
 dd.__globals__['protect_merge']=merge;ss.__globals__['protect_score']=score
 return dd,ss

def score32(heads,thresholds,row,p,t,q,initial):
 import numpy as np
 from head32_helpers import original25,extra,audit_extra
 first=original25(row,p,t,q,initial);more=extra(q,t['svlen']);audit_extra(q,t['svlen'],q['molecule_IDs_SHA256'],more)
 xx=np.asarray([first+more],np.float32);assert xx.shape==(1,32)and np.isfinite(xx).all()
 fold=int(hashlib.sha256(t['chrom'].encode()).hexdigest()[:8],16)%5;cp=heads[fold];z=(xx-cp['mean'])/cp['scale']
 a=np.maximum(z@cp['network.0.weight'].T+cp['network.0.bias'],0)@cp['network.2.weight'].T+cp['network.2.bias']
 b=np.maximum(np.einsum('ij,kj->ik',z,cp['network.0.weight'],optimize=False)+cp['network.0.bias'],0)
 b=np.einsum('ij,kj->ik',b,cp['network.2.weight'],optimize=False)+cp['network.2.bias']
 np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-5);v=float(a[0,0]);threshold=thresholds[fold];assert (v>=threshold)==(float(b[0,0])>=threshold)
 return dict(score=v,threshold=threshold,fold=fold,accept=v>=threshold,features32=xx[0].tolist())

def build_own_partitions(bam,candidates,j):
 """Existing complete-component policy, applied to fresh INS-prior windows."""
 from source_partition import components,compatible
 import svfusionnet.stage1.sage_lite as sage
 from svfusionnet.stage1.fuse_proposals import fuse_event_region
 from svfusionnet.stage1.score_proposals import score_proposal
 import own_input_helpers as oi
 result={};counts=collections.Counter();cfg=sage.SageLiteConfig()
 for i,d in enumerate(candidates):
  if d.get('svtype_prior')!='INS':continue
  j.gate('fresh_own_INS_source_partition');pos=int(d['start']);ch=d['chrom'];lo=max(0,pos-1024);hi=min(bam.get_reference_length(ch),pos+1024)
  rows=[];events={};sigs={};recordmap={};capped=False
  for k,r in enumerate(bam.fetch(ch,lo,hi)):
   if k>=4000:capped=True;break
   if r.is_unmapped or r.is_secondary or r.is_duplicate:continue
   rows.append(r);recordmap[digest(oi.rec(r,ch))]=oi.rec(r,ch)
   if r.mapping_quality<20:continue
   for s in sage._indel_signatures(r,cfg.min_indel_len):
    if s.svtype_hint!='INS'or not lo<=s.start<hi:continue
    length=abs(int(s.metadata.get('svlen',0)))
    if length<50:continue
    rev=bool(r.flag&16);e=dict(rid=r.query_name,source=0,chr1=ch,chr2=ch,pos1=s.start,pos2=s.start,qgap=length,rgap=0,a=dict(reverse=rev),b=dict(reverse=rev));h=digest(e);events[h]=e;sigs[h]=s
  if capped:counts['alignment_cap_UNKNOWN']+=1;continue
  allcs=components(list(events.values()))
  for c in allcs:
   names={e['rid']for e in c};position=int(statistics.median(e['pos1']for e in c));length=int(statistics.median(e['qgap']for e in c));depth={r.query_name for r in rows if r.mapping_quality>=20 and r.reference_start<=position<r.reference_end}
   reason=None
   if not all(compatible(a,b)for a in c for b in c):reason='nontransitive_bridge'
   elif len(names)!=len(c):reason='one_molecule_multiple_events'
   elif any(names&{e['rid']for e in other}and any(abs(a['pos1']-b['pos1'])<=100 for a in c for b in other)for other in allcs if other is not c):reason='shared_molecule_competing_component'
   elif len(names)<2:reason='support_below2'
   elif not names<=depth:reason='support_outside_depth'
   elif len(names)/max(1,len(depth))<.15:reason='fraction_below015'
   if reason:counts[reason]+=1;continue
   key=digest(sorted(digest(e)for e in c))
   if key in result:counts['exact_component_window_duplicate']+=1;continue
   pid='ownstage1_'+key[:24];proposal=fuse_event_region([sigs[digest(e)]for e in c],proposal_id=pid,merge_distance=150);score,unc=score_proposal(proposal);proposal.confidence_score=score;proposal.uncertainty_score=unc
   assert proposal.support_count==len(names)and proposal.svtype_prior=='INS'
   result[key]=dict(proposal_ID=pid,target=dict(svtype='INS',chrom=ch,start=position,end=position,svlen=length),events=c,records=list(recordmap.values()),members=sorted(names),support=len(names),depth=len(depth),fraction=len(names)/len(depth),source_proposal=proposal.to_dict())
   counts['qualified_unique']+=1
  if i%32==0:j.save(phase='fresh_own_INS_source_partition',source_anchor_index=i,own_partition_counts=dict(counts))
 return list(result.values()),dict(counts)

def own_item(d,bc,fa,j):
 import numpy as np
 import own_input_helpers as oi,binding_helpers as bh
 from svfusionnet.data.dataset import build_coverage_features
 from svfusionnet.data.feature_builder import FeatureConfig,FeatureBuilder
 from v13_HG00733_streaming_inputs_20261020 import enrich
 t=d['target'];oi.current_target=t;cfg=FeatureConfig(window_bp=2048,use_v7=True,max_reads=128,per_read_dim=22,pos_resolution=1024,per_pos_dim=18)
 cand=bc._candidate_from_dict(dict(chrom=t['chrom'],start=t['start'],end=t['end'],score=0.,evidence={},svtype_prior='INS',proposal_id='NEW_OWN_STAGE1:'+d['proposal_ID'],member_read_ids=d['members']))
 bounded=oi.BoundedBAM(bc._ALN);builder=oi.RecordedBuilder(cfg);image,tokens,meta=builder.build(bounded,fa,cand);builder.selected[1]=builder.selected[0]
 slots={slot*64+k:digest(v['record'])for slot in(0,1)for k,v in enumerate(builder.selected[slot])};rmap={digest(r):r for r in d['records']};need={}
 for e in d['events']:
  key=(e['rid'],e['chr1'],e['pos1'],e['qgap'],e['a']['reverse']);matches=[h for h,r in rmap.items()if key in set(bh.actual_event_keys(r))and r['MAPQ']>=20]
  if len(matches)!=1:raise bh.Unknown('source_event_alignment_identity_not_unique')
  need[matches[0]]=e
 plan,changes=bh.replacement_plan(slots,need);window=next(w for w in bounded.windows if w['end']-w['start']<=2048 and w['chrom']==t['chrom']);lo,hi=window['start'],window['end'];actual={}
 for k,r in enumerate(bc._ALN.fetch(t['chrom'],lo,hi)):
  if k>=4000:raise bh.Unknown('binding_alignment_cap4000')
  h=digest(bh.record(r))
  if h in set(slots.values())|set(need):actual[h]=r
 if (set(slots.values())|set(need))-set(actual):raise bh.Unknown('selected_or_required_alignment_unavailable')
 small=FeatureBuilder(FeatureConfig(window_bp=2048,use_v7=True,max_reads=64,per_read_dim=22,pos_resolution=1024,per_pos_dim=18));feature_cache={}
 def feat(h,slot):
  key=(h,slot)
  if key not in feature_cache:feature_cache[key]=small._build_read_features(None,t['chrom'],lo,hi,anchor=t['start'],slot=slot,window_reads=[actual[h]])[0].copy()
  return feature_cache[key]
 for idx,h in slots.items():np.testing.assert_allclose(feat(h,idx//64),image[idx],rtol=1e-6,atol=1e-6)
 for change in changes:image[change['index']]=feat(change['new_record_digest'],change['index']//64)
 bound=set()
 for idx,h in plan.items():
  if h not in need:continue
  e=need[h];image[idx,14:18]=np.asarray([(e['pos1']-t['start'])/500,(e['pos2']-t['start'])/500,math.log1p(e['qgap']),1],np.float32)
  v=image[idx]
  assert v[21]==1 and v[17]==1 and abs(math.expm1(float(v[16]))-e['qgap'])<max(.02,e['qgap']*2e-6)
  assert abs(float(v[14])*500+t['start']-e['pos1'])<1e-3 and abs(float(v[15])*500+t['start']-e['pos2'])<1e-3
  bound.add(digest(e))
 assert bound=={digest(e)for e in d['events']}
 # Same original Stage1 context transfer used by the retained own-INS branch.
 prop=d['source_proposal'];original=bc._candidate_from_dict(dict(prop,score=prop['confidence_score']));coverage=bc._build_coverage_in_memory(original,meta)
 row=dict(chrom=t['chrom'],candidate_start=t['start'],candidate_end=t['end'],svtype_prior='INS',mate_chrom=None,mate_pos=None,repeat_flag=meta.get('repeat_flag',0),v13_relation_key=digest(d['proposal_ID']),support=prop['support_count'],candidate_score=prop['confidence_score'],depth_mean=prop['evidence'].get('depth_mean',0))
 z=enrich(bc._ALN,row)
 return dict(image=image,tokens=tokens,coverage=np.asarray(coverage,np.float32),relations=z['relations'],padding_mask=z['padding_mask'],available=z['available']),dict(replacements=len(changes),all_source_event_digests=sorted(bound),complete_bound=True,row=row)

def main():
 sys.path[:0]=[str(B),str(V/'code/HG00733_e2e_support_20261020'),str(V/'code'),'/home/xlliu/SVFusionNet_code','/home/xlliu/SVFusionNet_code/scripts']
 from coldstart_common import Job
 j=Job(sys.argv[1],sys.argv[2]);rt=j.rt
 try:
  j.gate('load_frozen_models',True)
  import numpy as np,torch,pysam
  torch.set_num_threads(1);torch.set_num_interop_threads(1)
  from v13_HG00733_streaming_inputs_20261020 import configure_builder,enrich,load_retained,forward
  from v13_hypothesis_extent_schema import recover_INS_extent_from_cached_CIGAR
  from v13_quality_original_geometry_caller_schema_recovery2_week_20261009 import decode_one
  from v13_quality_fixed_typed_molecules_week_20261009 import geometry_record,identity
  from v13_NMS_finite_saved_receipt_runtime_BND_binding_missing_recovery1_20261010 import bind
  from v13_HG00733_reciprocal_export_20261020 import reciprocal_vcf
  from svfusionnet.data.vcf_utils import SVRecord
  import anchor_inventory as ai,own_input_helpers as oi,binding_helpers as bh
  S=rt.load(V/'logs'/(j.run+'.scope.json'));stage=rt.load(S['stage1']['path'],S['stage1']['SHA256']);rt.pin(stage['proposals']['path'],stage['proposals']['SHA256'])
  from global_discovery_contract import require_global_discovery
  sample=S['sample'];assert isinstance(sample,str)and sample,'Explicit output sample is required'
  if not S.get('allow_non_equivalent_regional_diagnostic',False):require_global_discovery(stage)
  for p,h in S['source_pins'].items():rt.pin(p,h)
  from observed_certificate import source_number_fixture_checks
  assert source_number_fixture_checks()==14
  heads={};thresholds={};hm=rt.load(B/'frozen_head_parameters.json')
  for h in hm['heads']:
   cp=h['checkpoint'];rt.pin(cp['path'],cp['SHA256'])
   with np.load(cp['path'],allow_pickle=False)as f:heads[h['outer_fold']]={k:f[k].copy()for k in f.files}
   thresholds[h['outer_fold']]=h['inner_threshold']
  core,head,hc=load_retained(V);bc,build=configure_builder(S['BAM'],S['reference'])
  # Extract the original coverage assignment once, without running a historical job.
  tree=ast.parse(Path(bc.__file__).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_build_one')
  assignments=[x for x in ast.walk(fn)if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id in('support','coverage')for t in x.targets)][:2];assert len(assignments)==2
  code=compile(ast.fix_missing_locations(ast.Module(body=assignments,type_ignores=[])),'original_coverage_assignment','exec')
  def coverage(cand,feat_meta):
   from svfusionnet.data.dataset import build_coverage_features
   ns=dict(cand=cand,feat_meta=feat_meta,build_coverage_features=build_coverage_features);exec(code,bc.__dict__,ns);return ns['coverage']
  bc._build_coverage_in_memory=coverage
  candidates=bc._load_current_candidates(stage['proposals']['path'],1000000);assert len(candidates)==stage['proposals']['records']
  source_rows=[json.loads(line)for line in Path(stage['proposals']['path']).read_text().splitlines()if line.strip()]
  assert len(source_rows)==len(candidates)
  for candidate,source_row in zip(candidates,source_rows):
   assert candidate['proposal_id']==source_row['proposal_id']
   if source_row.get('event_hypothesis'):candidate['event_hypothesis']=source_row['event_hypothesis']
  smoke=S.get('mode')=='smoke'
  if smoke:candidates=candidates[:256]
  rt.seal(j.F/'protocol_before_inference.json',dict(scope=S,truth_used=False,old_candidate_decision_or_feature_cache_used=False,frozen_network_and_heads=True,branches=['full_retained_neural','fixed_typed_physical','non_INS_prior_type_scoped_identity','finite_INS_and_DEL_NMS','frozen32_joint_acceptance','exact_observed_duplicate_canonical','complete_own_INS_partition_and_input_binding'],portable_population_rule='Q30 canonical DI plus physically qualified anchor-bound Q0-Q30 canonical DI; observed duplicates share only exact whole certificates',historical_experiment_population_membership_tables_replaced_by_fresh_rules=True,exact_historical_reproduction_NOT_assumed=True))
  opened=set();forbidden=[];allow=[j.F.resolve(),j.L.resolve(),Path(stage['proposals']['path']).parent.resolve(),Path(S.get('own_stage1',S['stage1'])['path']).parent.resolve()];data_roots=[(V/x).resolve()for x in['features','calls','evaluation','manifests','logs']]
  def audit(event,args):
   if event!='open'or not isinstance(args[0],(str,bytes,os.PathLike)):return
   flags=args[2]if len(args)>2 and isinstance(args[2],int)else 0
   if flags&(os.O_WRONLY|os.O_RDWR):return
   p=Path(os.fsdecode(args[0])).resolve();s=str(p)
   if any(p==base or base in p.parents for base in data_roots)and not any(p==base or base in p.parents for base in allow):forbidden.append(s);raise PermissionError('Cold caller forbids historical decision data: '+s)
   opened.add(s)
  sys.addaudithook(audit);pool=[];counts=collections.Counter();start=time.monotonic()
  with gzip.open(j.F/'fresh_main_predictions_and_physical.jsonl.gz','xt',compresslevel=3)as out:
   for lo in range(0,len(candidates),8):
    j.gate('fresh_full_neural_and_typed_evidence');items=[];rows=[];extents=[]
    for i in range(lo,min(lo+8,len(candidates))):
     im,tok,cov,row=build((i,candidates[i]));z=enrich(bc._ALN,row);row['v13_relation_key']=digest(dict(source=S.get('parent_key_namespace',stage['proposals']['SHA256']),index=i))
     ext=recover_INS_extent_from_cached_CIGAR(z['relations'],z['padding_mask'])[0]if row['svtype_prior']=='INS'and z['available']else(0 if row['svtype_prior']=='INS'else abs(row['candidate_end']-row['candidate_start']))
     counts['relation_available_inputs']+=bool(z['available']);counts['main_actual_inputs']+=1;rows.append(row);extents.append(ext);items.append(dict(image=im,tokens=tok,coverage=cov,relations=z['relations'],padding_mask=z['padding_mask'],available=z['available']))
    ps,native,geos=forward(core,head,hc,items);counts['main_actual_predictions']+=len(items)
    for k,(row,ext)in enumerate(zip(rows,extents)):
     i=lo+k;geo={n:a[k:k+1]for n,a in geos.items()};source_choice=None;p_current=ps[k];binding=None;baseline_input=dict(row=copy.deepcopy(row),input_extent=int(ext),probabilities=ps[k].tolist(),geometry={n:a.tolist()for n,a in geo.items()})
     if S.get('source_bound_geometry',False):
      from source_bound_geometry import decode_with_source
      rr,source_choice=decode_with_source(bc._ALN,candidates[i],row,ps[k],geo,decode_one,rt.check)
      source_choice['original_input_extent_unchanged']=int(ext)
      counts['source_geometry_'+source_choice['status']]+=1;counts['source_geometry_reason_'+source_choice['reason']]+=1
      if source_choice.get('geometry_changed'):counts['source_geometry_changed']+=1
     else:rr=decode_one(row,ps[k],geo)
     child=candidates[i].get('event_hypothesis')
     if S.get('source_bound_input',False)and child and child.get('source_choice',{}).get('status')=='SELECTED':
      source_choice=dict(child['source_choice'],geometry_changed=True)
      counts['child_source_binding_attempted']+=1
     if S.get('source_bound_input',False)and source_choice and source_choice.get('geometry_changed'):
      import event_bound_input as ebi
      try:
       rebound,rebound_row,rebound_extent,binding=ebi.rebuild(bc,candidates[i],row,source_choice,rt.check)
      except ebi.Unknown as e:
       binding=dict(status='UNKNOWN',reason=str(e),fallback='unchanged_geometry_control_with_original_input')
       counts['source_binding_UNKNOWN']+=1;counts['source_binding_UNKNOWN:'+str(e)]+=1
      else:
       pp,_,gg=forward(core,head,hc,[rebound]);p_current=pp[0];geo=gg;row=rebound_row;ext=rebound_extent
       rr,decode_status=ebi.decode_bound(row,p_current,geo,source_choice,decode_one);binding['decode_status']=decode_status
       counts['source_binding_BOUND']+=1;counts['source_binding_BOUND_'+source_choice['geometry']['svtype']]+=1
       counts['source_binding_decode_'+decode_status['status']]+=1
       for field in('image','tokens','coverage','relations','padding_mask'):
        arr=np.ascontiguousarray(rebound[field]);binding[field+'_SHA256']=hashlib.sha256(arr.tobytes()).hexdigest()
       binding['image_shape']=list(rebound['image'].shape);binding['relations_shape']=list(rebound['relations'].shape)
     saved=[]
     for ix,r in enumerate(rr):
      try:t=geometry_record(r)
      except ValueError as e:counts['decoded_geometry_UNKNOWN']+=1;continue
      r.id='cold_'+row['v13_relation_key']+'_'+r.svtype+'_'+str(ix);r._fixed_hypothesis=identity(row['v13_relation_key'],t,ext);r._source_key=row['v13_relation_key'];r._source_index=i
      r._fresh_q=None;r._fresh_row=row;r._fresh_prob=p_current.tolist();r._fresh_initial=float(r.qual);q=type_scoped_evidence(bc._ALN,row,t,ext,rt);r._fresh_q=q
      counts['physical_'+q['status']]+=1;counts['physical_reason_'+q.get('reason','resolved')]+=1;accepted=q['available']and q['emitted_by_fixed_policy']
      if r.qual>=15 and not accepted:saved.append(dict(target=t,initial_QUAL=r.qual,q=q,in_NMS=False));continue
      if r.qual<15:bind(r,dict(status='below_physical_scan_Q15',initial_QUAL=r.qual,hypothesis_identity=r._fixed_hypothesis),None)
      else:
       r.support=q['support'];bind(r,dict(status=q['status'],initial_QUAL=r.qual,hypothesis_identity=r._fixed_hypothesis),q)
      pool.append(r);saved.append(dict(record_ID=r.id,target=t,initial_QUAL=r.qual,q=q,in_NMS=True))
     out.write(json.dumps(bc._jsonable(dict(index=i,row=row,probabilities=p_current,geometry=geo,input_extent=ext,source_geometry=source_choice,event_input_binding=binding,baseline_input=baseline_input,outputs=saved)),separators=(',',':'))+'\n')
    done=min(lo+8,len(candidates));elapsed=time.monotonic()-start;j.save(phase='fresh_full_neural_and_typed_evidence',completed_candidates=done,total_candidates=len(candidates),counts=dict(counts),pool_records=len(pool),elapsed_seconds=elapsed);j.guard_output()
  # Generate and bind every prospective own-INS component, before final decisions.
  own_source=S.get('own_stage1',S['stage1']);own_stage=rt.load(own_source['path'],own_source['SHA256']);rt.pin(own_stage['proposals']['path'],own_stage['proposals']['SHA256']);proposals=[json.loads(line)for line in Path(own_stage['proposals']['path']).read_text().splitlines()]
  if smoke:proposals=[d for d in proposals if d.get('svtype_prior')=='INS'][:64]
  counts['own_INS_partition_branch_executed']+=1;own,owncounts=build_own_partitions(bc._ALN,proposals,j);own_predictions=[];bound_own=[]
  if smoke:
   assert own,'Smoke must exercise a real, truth-blind own-INS partition'
   own=own[:8]
  with gzip.open(j.F/'fresh_own_INS_predictions.jsonl.gz','xt',compresslevel=3)as out:
   for i,d in enumerate(own):
    j.gate('fresh_own_INS_full_input_binding_and_neural');reason=None;decision=None
    try:
     item,binding=own_item(d,bc,bc._FASTA,j);bound_own.append(d);p,_,_=forward(core,head,hc,[item]);p=p[0];qv=qual(p);decision=dict(accept=int(p.argmax())==1 and qv>=30,QUAL=qv,probabilities=p.tolist(),binding=binding)
     if decision['accept']:own_predictions.append((d,decision))
    except(oi.Withheld,bh.Unknown)as e:reason=str(e);owncounts['input_UNKNOWN:'+reason]=owncounts.get('input_UNKNOWN:'+reason,0)+1
    out.write(json.dumps(dict(proposal_ID=d['proposal_ID'],target=d['target'],members=d['members'],event_digests=sorted(digest(e)for e in d['events']),support=d['support'],depth=d['depth'],fraction=d['fraction'],decision=decision,UNKNOWN=reason),separators=(',',':'))+'\n')
    j.save(phase='fresh_own_INS_full_input_binding_and_neural',completed_own_candidates=i+1,total_own_candidates=len(own),own_counts=owncounts);j.guard_output()
  counts['NMS_branch_executed']+=1;operations=[];payload=rt.load(B/'static_NMS_functions.json');dd,ss=compile_nms(payload,bc._FASTA,operations);other=[r for r in pool if r.svtype!='BND'];canonical={}
  for r in pool:
   if r.svtype=='BND':
    key=tuple(sorted([(r.chrom,r.start,r.orientation),(r.mate_chrom,r.mate_pos,r.mate_orientation)]))
    if key not in canonical or r.qual>canonical[key].qual:canonical[key]=r
  final=ss(dd(copy.deepcopy(other)),cluster_window=500)+list(canonical.values());accepted=[]
  with gzip.open(j.F/'fresh_head32_decisions.jsonl.gz','xt',compresslevel=3)as out:
   for r in final:
    if r.svtype not in('INS','DEL'):
     if float(f'{r.qual:.2f}')>=30:accepted.append(r)
     continue
    q=r._fresh_q;original_emitted=float(f'{r.qual:.2f}')>=30
    anchors=ai.original_anchors(r._fresh_row);near=r.chrom==r._fresh_row['chrom']and min(abs(r.start-a)for a in anchors)<=100
    eligible=q['available']and q['emitted_by_fixed_policy']and(original_emitted or (r._fresh_initial<30 and near))
    if not eligible:out.write(json.dumps(dict(ID=r.id,head_eligible=False,initial_QUAL=r._fresh_initial,post_NMS_QUAL=r.qual,near_original_anchor=near))+'\n');continue
    counts['head32_actual_decisions']+=1;decision=score32(heads,thresholds,r._fresh_row,r._fresh_prob,geometry_record(r),q,r._fresh_initial)
    if decision['accept']:r.support=q['support'];accepted.append(r)
    out.write(json.dumps(dict(ID=r.id,head_eligible=True,initial_QUAL=r._fresh_initial,post_NMS_QUAL=r.qual,**decision))+'\n')
  # Entire own-component population, independent of truth or head scores.
  conflicts=set();bound_own.sort(key=lambda d:(d['target']['chrom'],d['target']['start'],d['proposal_ID']))
  for i,a in enumerate(bound_own):
   for b in bound_own[i+1:]:
    if a['target']['chrom']!=b['target']['chrom']or b['target']['start']-a['target']['start']>100:break
    ratio=min(a['target']['svlen'],b['target']['svlen'])/max(a['target']['svlen'],b['target']['svlen'])
    if ratio>=.7 or set(a['members'])&set(b['members']):conflicts.update((a['proposal_ID'],b['proposal_ID']))
  # Use only the completed-input subset for cross-component admission, matching
  # the historical binding-before-canonicalization order.
  for d,decision in own_predictions:
   if d['proposal_ID']in conflicts:continue
   t=d['target']
   if any(r.svtype=='INS'and r.chrom==t['chrom']and abs(r.start-t['start'])<=100 and min(abs(r.svlen),t['svlen'])/max(abs(r.svlen),t['svlen'])>=.7 for r in accepted):continue
   r=SVRecord(chrom=t['chrom'],start=t['start'],end=t['start']+1,svtype='INS',svlen=t['svlen'],qual=decision['QUAL'],support=d['support']);r.id='own_partition_'+d['proposal_ID'];accepted.append(r);counts['own_INS_added']+=1
  import dataclasses
  with gzip.open(j.F/'accepted_event_records.jsonl.gz','xt',compresslevel=3)as af:
   for record in accepted:af.write(json.dumps(dataclasses.asdict(record),separators=(',',':'))+'\n')
  assert counts['main_actual_inputs']==counts['main_actual_predictions']==len(candidates)
  assert len(heads)==len(thresholds)==5 and counts['own_INS_partition_branch_executed']==1 and counts['NMS_branch_executed']==1
  C=V/'calls'/j.run;C.mkdir();allow.append(C.resolve());vcf=C/'fresh.complete.five_types.vcf';export=reciprocal_vcf(accepted,vcf,S['reference'],sample)
  rt.seal(j.F/'NMS_operations.json',operations);j.guard_output()
  if smoke:
   assert bound_own,'Smoke must exercise complete real source-event input binding'
   if S.get('source_bound_input',False):
    # The first source shard is repeat-rich. Complete missing type interface
    # coverage prospectively from the same fresh pool; no truth or predictions
    # cache, and never inject these interface probes into the smoke VCF.
    probes=[]
    for needed in('INS','DEL'):
     if counts.get('source_binding_BOUND_'+needed,0)>0:continue
     from source_bound_geometry import inventory
     import event_bound_input as ebi
     failures=collections.Counter()
     all_sources=bc._load_current_candidates(stage['proposals']['path'],1000000)
     for probe_index,proposal in enumerate(all_sources):
      rt.check()
      if proposal.get('svtype_prior')!=needed:continue
      choice=inventory(bc._ALN,proposal,needed,rt.check)
      if choice['status']!='SELECTED':continue
      _,_,_,probe_row=build((probe_index,proposal));probe_row['v13_relation_key']=digest(dict(source=stage['proposals']['SHA256'],index=probe_index))
      try:item,rebuilt_row,extent,cert=ebi.rebuild(bc,proposal,probe_row,choice,rt.check)
      except ebi.Unknown as err:failures[str(err)]+=1;continue
      pp,_,gg=forward(core,head,hc,[item]);records,decoded=ebi.decode_bound(rebuilt_row,pp[0],gg,choice,decode_one)
      probes.append(dict(source_index=probe_index,type=needed,source_choice=choice,binding=cert,prediction=pp[0].tolist(),decode_status=decoded,failed_before_success=dict(failures),not_added_to_output=True))
      counts['source_binding_interface_probe_BOUND_'+needed]+=1
      break
     else:raise RuntimeError('No complete real source input interface probe for '+needed+': '+str(failures))
    rt.seal(j.F/'additional_real_source_type_interface_probes.json',dict(probes=probes,truth_used=False,not_inserted_into_VCF=True))
    assert all(counts.get('source_binding_BOUND_'+t,0)+counts.get('source_binding_interface_probe_BOUND_'+t,0)>0 for t in('INS','DEL')),'Smoke must execute real bound INS and DEL inputs'
  result=rt.seal(j.F/'complete_fresh_all_branches_before_truth.json',dict(all_checks_passed=True,mode='smoke'if smoke else'full_configured_scope',sample=sample,method_scope=stage.get('method_scope','EXPLICIT_NON_EQUIVALENT_REGIONAL_DIAGNOSTIC'),all_branches_recomputed_from_BAM=True,full_regional_scope_complete=not smoke,truth_read=False,historical_decision_cache_read=False,HG002_read=False,training_uses_development_sample=S.get('development_sample'),independent_test=False,exact_historical_reproduction_NOT_assumed=True,portable_population_semantics_require_regional_comparison=True,candidate_count=len(candidates),own_component_count=len(own),accepted_events=dict(path=str(j.F/'accepted_event_records.jsonl.gz'),SHA256=rt.sha(j.F/'accepted_event_records.jsonl.gz')),branch_manifest=dict(neural_inputs=counts['main_actual_inputs'],neural_predictions=counts['main_actual_predictions'],relation_available=counts['relation_available_inputs'],frozen_head_folds=len(heads),head32_decisions=counts['head32_actual_decisions'],physical_outputs=sum(v for k,v in counts.items()if k.startswith('physical_')and not k.startswith('physical_reason_')),own_partition_executed=True,own_inputs=len(own),NMS_executed=True,reciprocal_export_executed=True),counts=dict(counts),own_counts=owncounts,VCF=dict(path=str(vcf),SHA256=rt.sha(vcf)),export=export,opened_input_paths=sorted(opened),forbidden_read_attempts=forbidden,source_bound_geometry_enabled=bool(S.get('source_bound_geometry',False)),source_geometry_policy=S.get('source_geometry_policy'),original_input_extent_and_physical_thresholds_unchanged=not S.get('source_bound_input',False),source_bound_input_enabled=bool(S.get('source_bound_input',False)),source_bound_input_policy=S.get('source_bound_input_policy'),physical_thresholds_unchanged=True))
  j.save(status='SMOKE_COMPLETE'if smoke else'ALL_BRANCHES_COLD_OUTPUT_COMPLETE',phase='smoke_no_benchmark'if smoke else'separate_evaluation_pending',receipt=result,counts=dict(counts),candidate_count=len(candidates),own_candidates=len(own))
 except BaseException as e:j.save(status='FAILED',error=str(e),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
