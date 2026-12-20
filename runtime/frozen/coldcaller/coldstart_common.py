"""Immediate single-thread execution authorized by the user; retain RAM/disk guards."""
import json,os,time
from pathlib import Path
V=Path('/home/xlliu/SVFusionNet_work/v13')

def cpu_sample():
 def sample():return list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
 a=sample();time.sleep(1);b=sample();d=[y-x for x,y in zip(a,b)]
 return 1-(d[3]+d[4])/max(1,sum(d))

class Job:
 def __init__(self,run,cpu):
  import sys
  sys.path[:0]=[str(V/'code'),'/home/xlliu/SVFusionNet_code','/home/xlliu/SVFusionNet_code/scripts']
  from v13_physical_runtime_no_global_deadline_20261017 import Runtime,utc
  self.rt=Runtime(None,8);self.utc=utc;os.sched_setaffinity(0,{int(cpu)})
  self.run=run;self.F=V/'features'/run;self.L=V/'logs'/run
  self.state=dict(run=run,pid=os.getpid(),status='PREPARING',started_UTC=utc(),HG002_read=False,CPU_wait_disabled_by_user=True,threads=1)
  self.last_pressure=0;self.save()
 def save(self,**kw):
  self.state.update(kw,actual_UTC=self.utc());p=self.L/'state.tmp.json';p.write_text(json.dumps(self.state,indent=2));p.replace(self.L/'state.json')
 def gate(self,phase,force=False):
  self.rt.check();now=time.monotonic()
  if not force and now-self.last_pressure<30:return
  self.last_pressure=now
  self.save(status='RUNNING',phase=phase,load1=os.getloadavg()[0],resources=self.rt.check(True),reason='User authorized immediate single-thread work regardless of CPU load; RAM/disk protections retained')
 def guard_output(self):
  self.rt.check()
  if sum(p.stat().st_size for b in [self.F,self.L] for p in b.rglob('*')if p.is_file())>1024**3:raise RuntimeError('New compact output budget 1GiB exceeded')
