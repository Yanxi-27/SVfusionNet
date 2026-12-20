"""BAM/reference/frozen-bundle -> global discovery -> all branches -> one VCF.

No historical proposals, neural decisions, truth or benchmark are inputs.
Contig shards preserve global proposal values and do not split a chromosome.
"""
import argparse,collections,gzip,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parent
V=Path('/home/xlliu/SVFusionNet_work/v13')
sys.path[:0]=[str(B),str(V/'code/HG00733_e2e_support_20261020'),str(V/'code'),'/home/xlliu/SVFusionNet_code','/home/xlliu/SVFusionNet_code/scripts']

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--bam',required=True);p.add_argument('--reference',required=True);p.add_argument('--sample',required=True);p.add_argument('--cpu',type=int,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--interface-smoke');a=p.parse_args()
 from v13_physical_runtime_no_global_deadline_20261017 import Runtime,utc,stat
 from v13_quality_typed_caller_contract_missing_recovery1_terminal_control4_week_20261009 import proc_record
 rt=Runtime(None,8);os.sched_setaffinity(0,{a.cpu})
 R=a.run;F=V/'features'/R;L=V/'logs'/R
 state=dict(run=R,status='PREPARING',started_UTC=utc(),pid=os.getpid(),sample=a.sample,one_external_entry=True,truth_read=False,historical_decision_cache_read=False,children={})
 def save(**kw):
  state.update(kw,actual_UTC=utc());t=L/'state.tmp.json';t.write_text(json.dumps(state,indent=2));t.replace(L/'state.json')
 def directories(run):
  for folder in ('features','logs'):
   q=V/folder/run;assert not q.exists();q.mkdir()
  (V/'logs'/run/'state.json').write_text(json.dumps(dict(run=run,status='PENDING_CHECKS',actual_UTC=utc())))
 def launch(run,worker,cpu):
  args=[sys.executable,'-u',str(B/worker),run,str(cpu)]
  with(V/'logs'/(run+'.stdout.log')).open('xb')as out,(V/'logs'/(run+'.stderr.log')).open('xb')as err:
   ch=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
  time.sleep(.15);assert ch.poll()is None,'Worker exited at launch'
  owner=proc_record(Path('/proc')/str(ch.pid));state['children'][run]=dict(owner=owner,args=args)
  rt.seal(V/'logs'/(run+'.exact_launch.json'),dict(owner=owner,args=args,worker_SHA256=rt.sha(B/worker)))
  save();return ch
 def await_child(ch,run):
  while ch.poll()is None:rt.check();save(phase='waiting_'+run);time.sleep(5)
  st=json.loads((V/'logs'/run/'state.json').read_text())
  if ch.returncode or st['status']=='FAILED':raise RuntimeError('Worker failure '+run+': '+str(st.get('error')))
  return rt.load(st['receipt']['path'],st['receipt']['SHA256']),st['receipt']
 try:
  assert R.startswith('unified_WG_')and 1<=a.workers<=4
  assert F.is_dir()and L.is_dir()
  assert Path(a.bam).is_file()and Path(a.reference).is_file()
  hm=rt.load(B/'frozen_head_parameters.json');assert len(hm['heads'])==5
  pins={str(q):rt.sha(q)for q in B.iterdir()if q.is_file()}
  for q in [V/'checkpoints/pilot_full_train_20261007_parallel1/v13_epoch_04.pt',V/'checkpoints/auxiliary_relation_supervision_20261007_1/relation_direct_epoch_08.pt']:
   pins[str(q)]=rt.sha(q)
  for h in hm['heads']:rt.pin(h['checkpoint']['path'],h['checkpoint']['SHA256']);pins[h['checkpoint']['path']]=h['checkpoint']['SHA256']
  inputs=dict(BAM=stat(a.bam),BAM_index=rt.sha(a.bam+'.bai'),reference=stat(a.reference),reference_index=rt.sha(a.reference+'.fai'))
  protocol=rt.seal(F/'external_inputs_and_frozen_branches.json',dict(inputs=inputs,source_pins=pins,required_branches=['global_Stage1','full_core_plus_relation_readout','fixed_typed_physical','type_scoped_identity','five_fold_head32','own_INS_partition_binding_forward','fixed_NMS','reciprocal_five_type_export'],workers=a.workers,truth_forbidden=True,old_decisions_forbidden=True,development_sample=True))
  save(status='RUNNING',phase='fresh_global_Stage1',protocol=protocol)
  run=R+'_stage1';directories(run)
  rt.seal(V/'logs'/(run+'.scope.json'),dict(sample=a.sample,BAM=a.bam,reference=a.reference,inference_contigs=[]))
  ch=launch(run,'portable_stage1.py',a.cpu);global_stage,global_ref=await_child(ch,run)
  assert not global_stage['truth_read']and not global_stage['old_candidates_read']
  src=Path(global_stage['proposals']['path']);rt.pin(src,global_stage['proposals']['SHA256'])
  rows=[json.loads(x)for x in src.read_text().splitlines()if x.strip()];assert len(rows)==global_stage['proposals']['records']
  counts=collections.Counter(r['chrom']for r in rows);groups=[[]for _ in range(a.workers)];loads=[0]*a.workers
  for chrom,n in sorted(counts.items(),key=lambda x:(-x[1],x[0])):
   i=min(range(a.workers),key=lambda k:(loads[k],k));groups[i].append(chrom);loads[i]+=n
  if a.interface_smoke:
   while True:
    rt.check();sm=json.loads((V/'logs'/a.interface_smoke/'state.json').read_text())
    if sm['status']=='FAILED':raise RuntimeError('Branch interface smoke failed: '+str(sm.get('error')))
    if sm['status']=='SMOKE_COMPLETE':break
    save(phase='global_discovery_done_waiting_branch_interface_smoke',global_stage1=global_ref);time.sleep(5)
   probe=rt.load(sm['receipt']['path'],sm['receipt']['SHA256']);assert probe['all_branches_recomputed_from_BAM']and probe['branch_manifest']['own_inputs']>0
  active=[];shards=[]
  from global_discovery_contract import write_inference_shard
  for i,chroms in enumerate(groups):
   if not chroms:continue
   shardrun=R+'_shard'+str(i);directories(shardrun);SF=V/'features'/shardrun;target=SF/'fresh.proposals.jsonl'
   contract=write_inference_shard(src,global_stage['proposals']['SHA256'],len(rows),target,global_stage,chroms)
   stage=dict(global_stage,proposals=dict(path=str(target),SHA256=rt.sha(target),records=contract['selected_records']),inference_contigs=chroms)
   ref=rt.seal(SF/'fresh_stage1_complete.json',stage);rt.seal(SF/'inference_shard_contract.json',contract)
   scope=dict(stage1=ref,sample=a.sample,BAM=a.bam,reference=a.reference,source_pins=pins,mode='full_configured_scope',source_bound_geometry=False,source_bound_input=False,development_sample=True,parent_key_namespace=global_stage['proposals']['SHA256'],new_BAM_discovery_this_invocation=True)
   rt.seal(V/'logs'/(shardrun+'.scope.json'),scope)
   cpu=(a.cpu+2+i)%36;active.append((shardrun,launch(shardrun,'coldcaller_runtime.py',cpu)));shards.append(dict(run=shardrun,contigs=chroms,expected_candidates=contract['selected_records']))
  save(phase='all_branches_parallel_shards',shards=shards,global_stage1=global_ref)
  completed=[]
  for shardrun,ch in active:
   result,ref=await_child(ch,shardrun)
   assert result['all_branches_recomputed_from_BAM']and not result['truth_read']and not result['historical_decision_cache_read']and not result['forbidden_read_attempts']
   completed.append((result,ref))
  assert sum(x['candidate_count']for x,_ in completed)==len(rows)
  import pysam
  from svfusionnet.data.vcf_utils import SVRecord
  from v13_HG00733_reciprocal_export_20261020 import reciprocal_vcf
  records=[];canonical={};accepted_per_shard=[]
  for result,ref in completed:
   af=result['accepted_events'];rt.pin(af['path'],af['SHA256']);n=0
   with gzip.open(af['path'],'rt')as f:
    for line in f:
     r=SVRecord(**json.loads(line));n+=1
     if r.svtype=='BND':
      key=tuple(sorted(((r.chrom,r.start,r.orientation),(r.mate_chrom,r.mate_pos,r.mate_orientation))))
      if key not in canonical or r.qual>canonical[key].qual:canonical[key]=r
     else:records.append(r)
   accepted_per_shard.append(n)
  records.extend(canonical.values());C=V/'calls'/R;C.mkdir();vcf=C/'fresh.complete.five_types.vcf'
  export=reciprocal_vcf(records,vcf,a.reference,a.sample)
  gz=str(vcf)+'.gz';pysam.tabix_compress(str(vcf),gz,force=False);pysam.tabix_index(gz,preset='vcf',force=False)
  branches=[x['branch_manifest']for x,_ in completed]
  assert all(x['frozen_head_folds']==5 and x['own_partition_executed']and x['NMS_executed']and x['reciprocal_export_executed']for x in branches)
  assert sum(x['head32_decisions']for x in branches)>0 and sum(x['own_inputs']for x in branches)>0
  assert inputs['BAM']==stat(a.bam)and inputs['reference']==stat(a.reference)
  root=rt.seal(F/'complete_unified_BAM_to_VCF_before_truth.json',dict(all_checks_passed=True,protocol=protocol,global_stage1=global_ref,shard_roots=[r for _,r in completed],candidate_count=len(rows),branch_manifests=branches,accepted_events_per_shard=accepted_per_shard,VCF=dict(path=gz,SHA256=rt.sha(gz)),export=export,truth_read=False,historical_decision_cache_read=False,whole_genome_complete=True,exact_historical_best_reproduced='PENDING_SEPARATE_EVALUATION',BND_global_canonicalization=True,contigs_never_split=True,development_not_independent=True))
  save(status='WHOLE_GENOME_COLD_OUTPUT_COMPLETE',phase='separate_evaluation_pending',receipt=root,VCF=root)
 except BaseException as e:
  save(status='FAILED',error=str(e),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
