"""Avoid collecting unused foreign RSS/tasks; retain project accounting and activity.
Only installed explicitly in an isolated process. Existing files untouched.
"""
import os,types

def install(runtime):
 original=runtime.snapshot
 namespace=dict(original.__globals__)
 full=namespace['proc_record'];root=str(namespace['V'])
 counts={'scanned':0,'full_project_records':0}
 def record(p):
  counts['scanned']+=1
  # UID/stat/activity are needed for every visible process. Foreign commands,
  # status and task directories are never needed by this resource consumer.
  uid=p.stat().st_uid
  raw=(p/'stat').read_text();f=raw[raw.rfind(')')+2:].split()
  cmd=(p/'cmdline').read_bytes().replace(bytes([0]),b' ').decode(errors='replace') if uid==os.geteuid() else ''
  if uid==os.geteuid() and root in cmd:
   counts['full_project_records']+=1
   # Reuse the original full reader, preserving its own-process schema.
   z=full(p)
   if z['uid']!=uid or z['start_ticks']!=int(f[19]):raise ProcessLookupError('PID changed during snapshot')
   return z
  return dict(pid=int(p.name),uid=uid,start_ticks=int(f[19]),cpu_ticks=int(f[11])+int(f[12]),cmdline=cmd)
 namespace['proc_record']=record
 runtime.snapshot=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
 return dict(original=original,optimized=runtime.snapshot,counts=counts)
