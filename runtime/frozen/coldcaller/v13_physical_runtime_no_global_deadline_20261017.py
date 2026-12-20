"""Human authorized no global experiment time restriction; retain resource and506GiB guards. Previous runtimes untouched."""
import datetime, hashlib, json, os, signal, time
from pathlib import Path
V = Path('/home/xlliu/SVFusionNet_work/v13')
OUTER = None # Human explicitly removed fixed experiment time restrictions20261017
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def stat(p):
    p=Path(p); s=p.stat()
    return dict(resolved_path=str(p.resolve()), dev=s.st_dev, inode=s.st_ino, size=s.st_size, mtime_ns=s.st_mtime_ns)
class Runtime:
    def __init__(self, seconds, memory_gib):
        import resource
        self.resource=resource; self.beg=time.monotonic(); self.last=-10; self.seconds=seconds; self.sources={}
        os.nice(19); os.sched_setaffinity(0,{7})
        resource.setrlimit(resource.RLIMIT_AS,(memory_gib*2**30,memory_gib*2**30))
        if seconds is not None:resource.setrlimit(resource.RLIMIT_CPU,(seconds,seconds+10))
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Fixed new stage wall budget')))
        if seconds is not None:signal.alarm(seconds)
        import sys
        sys.path.insert(0,str(V/'code'))
        from v13_quality_typed_caller_contract_missing_recovery1_terminal_control4_week_20261009 import resource_snapshot
        self.snapshot=resource_snapshot
        self.check(True)
    def check(self, force=False):
        now=time.monotonic()
        if self.seconds is not None and now-self.beg>self.seconds:raise RuntimeError('Bounded operational helper timeout')
        if not force and now-self.last<2:return
        self.last=now; r,_=self.snapshot()
        listed=any(m['pid']==os.getpid() for m in r['actual_owned_members'])
        if (r['all_own_v13_threads']+(0 if listed else 1)>r['half_online_CPU_limit'] or
            r['all_own_v13_RSS_GiB']+(0 if listed else self.resource.getrusage(self.resource.RUSAGE_SELF).ru_maxrss/2**20)>32 or
            r['available_RAM_GiB']<32 or r['disk_GiB']<506 or len(list(Path('/proc/self/task').iterdir()))!=1):
            raise RuntimeError('Own half/thread1/RSS32/RAM32/disk30 protection')
        return r
    def sha(self,p):
        h=hashlib.sha256()
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(8*2**20),b''):self.check();h.update(b)
        return h.hexdigest()
    def pin(self,p,h=None):
        p=Path(p); a=self.sha(p)
        if h is not None and a!=h:raise RuntimeError('Immutable source SHA '+str(p))
        if str(p) in self.sources and self.sources[str(p)]!=a:raise RuntimeError('Changed source '+str(p))
        self.sources[str(p)]=a;return p
    def load(self,p,h=None):return json.loads(self.pin(p,h).read_text())
    def seal(self,p,x):
        p=Path(p)
        with p.open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
        return dict(path=str(p),SHA256=self.sha(p))
    def journal(self,p,x):
        with Path(p).open('a') as f:f.write(json.dumps(x,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
    def verify_sources(self):
        for p,h in list(self.sources.items()):
            if self.sha(p)!=h:raise RuntimeError('Original source changed '+p)
