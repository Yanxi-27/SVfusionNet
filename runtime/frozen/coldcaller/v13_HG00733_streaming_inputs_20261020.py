"""Use the original feature/cache arithmetic in memory, without NPZ writes."""
import ast,copy,json
from pathlib import Path
def compile_original_builder(bc):
 tree=ast.parse(Path(bc.__file__).read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_build_one')
 body=next(n for n in node.body if isinstance(n,ast.Try)).body
 end=next(i for i,n in enumerate(body)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='meta'for t in n.targets)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=='_jsonable')
 f=ast.FunctionDef(name='build_in_memory',args=node.args,body=ast.parse('idx, d = task').body+copy.deepcopy(body[:end+1])+[ast.Return(value=ast.Tuple(elts=[ast.Name(id=k,ctx=ast.Load())for k in ['image','tokens','coverage','meta']],ctx=ast.Load()))],decorator_list=[])
 ns=bc.__dict__;exec(compile(ast.fix_missing_locations(ast.Module(body=[f],type_ignores=[])),'original_build_arithmetic_no_file_IO','exec'),ns)
 return ns['build_in_memory']
def configure_builder(bam,fasta):
 import pysam,build_v12_inference_cache as bc
 from svfusionnet.data.feature_builder import FeatureBuilder,FeatureConfig
 bc._ALN=pysam.AlignmentFile(str(bam),'rb',threads=1);bc._FASTA=pysam.FastaFile(str(fasta));bc._BUILDER=FeatureBuilder(FeatureConfig(window_bp=2048,use_v7=True,max_reads=128,per_read_dim=22,pos_resolution=1024,per_pos_dim=18))
 return bc,compile_original_builder(bc)
def enrich(bam,row):
 from v13_relation_features import extract_relations,read_events
 from v13_structural_geometry import collect_local_events
 from v13_chain_geometry_vcf import chain_hypotheses
 z=extract_relations(bam,row,record_cap=4000);events,available=collect_local_events(bam,row,read_events)
 clean={k:row.get(k)for k in ['chrom','candidate_start','candidate_end','mate_chrom','mate_pos']}
 row['chain_geometry']={t:chain_hypotheses(events,clean,t)if available else []for t in ['DEL','INS','DUP','INV','BND']}
 return z
def load_retained(V):
 import torch
 from torch import nn
 from svfusionnet.models import SVFusionNet
 from v13_relation_adapter import V13Core
 ck=torch.load(V/'checkpoints/pilot_full_train_20261007_parallel1/v13_epoch_04.pt',map_location='cpu',weights_only=True);hc=torch.load(V/'checkpoints/auxiliary_relation_supervision_20261007_1/relation_direct_epoch_08.pt',map_location='cpu',weights_only=True)
 core=V13Core(SVFusionNet(**ck['config']['model']),24,ck['config']['model']['d_model']);core.load_state_dict(ck['model_state'],strict=True);core.eval()
 head=nn.Linear(257,6);head.load_state_dict(hc['readout_state'],strict=True);head.eval()
 for model in [core,head]:
  for p in model.parameters():p.requires_grad_(False)
 return core,head,hc
def forward(core,head,hc,items):
 import numpy as np,torch
 capture=[];hook=core.relation_adapter.register_forward_hook(lambda m,a,o:capture.append(o.detach()))
 ta=lambda key:torch.from_numpy(np.stack([x[key]for x in items]))
 try:
  with torch.inference_mode():
   o=core(ta('image'),ta('tokens'),coverage_features=ta('coverage'),relations=ta('relations'),relation_padding_mask=ta('padding_mask'),relation_available=torch.tensor([x['available']for x in items],dtype=torch.bool))
   assert len(capture)==1
   raw=torch.cat([capture.pop(),(~ta('padding_mask')).float().mean(1)[:,None]],1)
   native=torch.softmax(o['logits'],1);prob=torch.softmax(torch.log(native.clip(1e-30))+head((raw-hc['mu'])/hc['sd'])*torch.tensor([x['available']for x in items])[:,None],1)
   return prob.numpy().copy(),native.numpy().copy(),{k:o[k].numpy().copy()for k in ['bp_bin_logits','len_bin_logits','bp_residual','len_residual']}
 finally:hook.remove()
