"""Run the retained SVFusionNet caller from an indexed BAM and reference."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL_V13='/home/xlliu/SVFusionNet_work/v13'
ORIGINAL_CORE='/home/xlliu/SVFusionNet_code'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as stream:
  for block in iter(lambda:stream.read(4*2**20),b''):h.update(block)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in['bam','reference','sample','output']:p.add_argument('--'+name,required=True)
 p.add_argument('--workers',type=int,choices=[1,2,3,4],default=1)
 p.add_argument('--cpu',type=int)
 p.add_argument('--preflight-only',action='store_true')
 a=p.parse_args()
 if sys.platform!='linux':p.error('The frozen caller requires Linux with /proc and /dev/shm.')
 if not a.sample or any(c.isspace()for c in a.sample):p.error('Sample must be a nonempty identifier without whitespace.')
 bam=Path(a.bam).resolve(strict=True);reference=Path(a.reference).resolve(strict=True)
 assert Path(str(reference)+'.fai').is_file(),'Reference FASTA index is required.'
 assert any(q.is_file()for q in[Path(str(bam)+'.bai'),bam.with_suffix('.bai'),Path(str(bam)+'.csi'),bam.with_suffix('.csi')]),'BAM index is required.'
 out=Path(a.output).absolute();assert not out.exists(),'Use a new output directory; previous runs are preserved.'
 cpu=a.cpu if a.cpu is not None else min(os.sched_getaffinity(0));assert cpu in os.sched_getaffinity(0)
 manifest=json.loads((ROOT/'RELEASE_MANIFEST.json').read_text())
 for relative,digest in manifest['files'].items():assert sha(ROOT/relative)==digest,'Release file changed: '+relative
 out.mkdir(parents=True);out=out.resolve();v13=out/'runtime/v13';v13.mkdir(parents=True)
 paper=v13/'experiments/call';paper.mkdir(parents=True)
 def relocated(text):return text.replace(ORIGINAL_V13,str(v13)).replace(ORIGINAL_CORE,str(ROOT))
 def copy_text_tree(source,target):
  shutil.copytree(source,target)
  for q in target.rglob('*'):
   if q.is_file()and q.suffix in['.py','.json','.yaml','.yml']:
    q.write_text(relocated(q.read_text(encoding='utf-8-sig')))
 copy_text_tree(ROOT/'runtime/backend',v13/'code')
 copy_text_tree(ROOT/'runtime/frozen/coldcaller',paper/'frozen/coldcaller')
 copy_text_tree(ROOT/'runtime/launcher',paper/'launcher')
 shutil.copytree(ROOT/'runtime/checkpoints',v13/'checkpoints')
 if(ROOT/'runtime/assets').is_dir():copy_text_tree(ROOT/'runtime/assets',v13/'features')
 original=json.loads((ROOT/'runtime/coldcaller_manifest.json').read_text());current=dict(original)
 current['files']={name:sha(paper/'frozen/coldcaller'/name)for name in original['files']}
 for key in['external_checkpoint_pins','baseline_postprocessing_source_pins']:
  current[key]={relocated(path):sha(relocated(path))for path in original[key]}
 (paper/'frozen/coldcaller_manifest.json').write_text(json.dumps(current,indent=2))
 guard_path=paper/'launcher/tmpfs_physical_input_guard.py'
 volatile=Path('/dev/shm')/('SVFusionNet_'+str(os.getuid())+'_'+hashlib.sha256(str(out).encode()).hexdigest()[:16])
 assert not volatile.exists();volatile.mkdir(mode=0o700)
 text=guard_path.read_text();old="TMPFS_ROOT = TMPFS_PARENT/'xlliu_SVFusionNet_TRAIN_HG00514_10x_20261028_1'";assert text.count(old)==1
 guard_path.write_text(text.replace(old,'TMPFS_ROOT = Path('+repr(str(volatile))+')'))
 spec=importlib.util.spec_from_file_location('portable_tmpfs_guard',str(guard_path));guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
 st=volatile.stat();scope=dict(path=str(volatile),root_identity=dict(device=st.st_dev,inode=st.st_ino,UID=st.st_uid),mount=guard.mount_identity(Path('/proc/self/mountinfo').read_text()),durable_on_reboot=False,maximum_output_bytes=12*2**30,aggregate_RSS_plus_tmpfs_limit_bytes=32*2**30)
 (paper/'frozen/volatile_scope.json').write_text(json.dumps(dict(volatile_storage=scope),indent=2))
 env=dict(os.environ,PYTHONPATH=str(ROOT/'runtime/torch_bootstrap')+os.pathsep+str(ROOT),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
 command=[sys.executable,'-B',str(paper/'launcher/cold_entry.py'),'--root',str(paper),'--run','SVFusionNet_call','--bam',str(bam),'--reference',str(reference),'--sample',a.sample,'--cpu',str(cpu),'--workers',str(a.workers)]
 if a.preflight_only:command.append('--preflight-only')
 (out/'launch.json').write_text(json.dumps(dict(command=command,source_release=manifest['release'],preflight_only=a.preflight_only,scientific_thresholds_changed=False,path_relocation_only=True),indent=2))
 try:
  with(out/'run.log').open('xb')as log:
   result=subprocess.run(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  if result.returncode:raise RuntimeError('Caller failed; inspect '+str(out/'run.log'))
  if not a.preflight_only:
   run=paper/'runs/SVFusionNet_call'
   for source,target in [('control.five_types.vcf.gz','SVFusionNet.vcf.gz'),('control.five_types.vcf.gz.tbi','SVFusionNet.vcf.gz.tbi'),('baseline_receipt.json','prediction_receipt.json')]:shutil.copy2(run/source,out/target)
  print(json.dumps(dict(status='PREFLIGHT_COMPLETE'if a.preflight_only else'COMPLETE',output=str(out),prediction=None if a.preflight_only else str(out/'SVFusionNet.vcf.gz'))))
 finally:
  if volatile.exists()and not any(volatile.iterdir()):volatile.rmdir()
if __name__=='__main__':main()
