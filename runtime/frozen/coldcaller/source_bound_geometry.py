"""Truth-blind, candidate-member operation geometry. No new candidate or score rule.

Select one unambiguous complete CIGAR event cohort among original source members.
The network type is unchanged. All target-dependent physical evidence is recomputed
by the caller after selection. Two competing cohorts cause abstention, even if one
has more support. Close operations are never summed.
"""
import ast,collections,copy,hashlib,inspect,json,statistics

POLICY=dict(version='source_bound_complete_operation_v1',MAPQ=20,min_length=50,
            anchor_radius=100,flank_reference_bp=100,min_flank_match_bp=50,
            min_molecules=2,min_length_ratio=.7,alignment_cap=4000,event_cap=2000,
            source_members_only=True,compound_operations=False,
            fallback='unchanged_original_decode',confidence_or_support_gate_changed=False)

def digest(x):
 return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def compatible(a,b):
 if a['chrom']!=b['chrom']or a['svtype']!=b['svtype']:return False
 if abs(a['start']-b['start'])>100:return False
 if min(a['svlen'],b['svlen'])/max(a['svlen'],b['svlen'])<.7:return False
 return a['svtype']!='DEL'or abs(a['end']-b['end'])<=100

def choose(events,complete=True,reason=None):
 if not complete:return dict(status='UNKNOWN',reason=reason or'incomplete_inventory')
 # Repeated primary/supplementary observations of the same molecule geometry
 # are not additional molecules. Distinct operations on a molecule are retained.
 bykey={}
 for e in events:
  key=(e['rid'],e['start'],e['end'],e['svlen'],e['query_start'],e['query_end'],e['reverse'])
  bykey.setdefault(key,e)
 values=[bykey[k]for k in sorted(bykey)];n=len(values);neighbors=[{i}for i in range(n)]
 for i in range(n):
  for j in range(i+1,n):
   if compatible(values[i],values[j]):neighbors[i].add(j);neighbors[j].add(i)
 remaining=set(range(n));cohorts=[]
 while remaining:
  found={min(remaining)};todo=list(found)
  while todo:
   new=neighbors[todo.pop()]-found;found.update(new);todo.extend(sorted(new))
  remaining-=found;es=[values[i]for i in sorted(found)];molecules={e['rid']for e in es}
  if len(molecules)<2:continue
  cohorts.append(dict(events=es,molecules=sorted(molecules),pairwise=all(found<=neighbors[i]for i in found),one_operation_per_molecule=len(es)==len(molecules)))
 summary=[dict(molecules=len(c['molecules']),pairwise=c['pairwise'],one_operation_per_molecule=c['one_operation_per_molecule'])for c in cohorts]
 if not cohorts:return dict(status='UNCHANGED',reason='no_complete_source_cohort_support2',cohorts=summary)
 if len(cohorts)!=1:return dict(status='UNCHANGED',reason='multiple_supported_source_events',cohorts=summary)
 c=cohorts[0]
 if not c['pairwise']:return dict(status='UNCHANGED',reason='nontransitive_source_event_bridge',cohorts=summary)
 if not c['one_operation_per_molecule']:return dict(status='UNCHANGED',reason='multiple_operations_per_source_molecule',cohorts=summary)
 es=c['events'];pos=int(round(statistics.median(e['start']for e in es)));length=int(round(statistics.median(e['svlen']for e in es)));typ=es[0]['svtype']
 geometry=dict(chrom=es[0]['chrom'],start=pos,end=pos+length if typ=='DEL'else pos+1,svtype=typ,svlen=length)
 return dict(status='SELECTED',reason='unique_complete_source_operation_cohort',geometry=geometry,
             source_molecules=c['molecules'],source_molecule_digest=digest(c['molecules']),
             operation_digests=sorted(digest(e)for e in es),operations=es,cohorts=summary)

def inventory(bam,proposal,typ,check=lambda:None):
 members=set(proposal.get('member_read_ids')or[])
 if len(members)<2:return dict(status='UNCHANGED',reason='source_member_list_missing_or_below2')
 chrom=proposal['chrom'];anchor=int(proposal['start'])
 if chrom not in bam.references or not 0<=anchor<bam.get_reference_length(chrom):return dict(status='UNKNOWN',reason='source_anchor_out_of_reference')
 lo=max(0,anchor-128);hi=min(bam.get_reference_length(chrom),anchor+129)
 events=[];scanned=0;source_alignments=0;complete=True;reason=None
 for read in bam.fetch(chrom,lo,hi):
  scanned+=1
  if scanned%128==1:check()
  if scanned>4000:complete=False;reason='alignment_cap4000';break
  if read.is_unmapped or read.is_secondary or read.is_duplicate or read.mapping_quality<20 or read.query_name not in members:continue
  source_alignments+=1;ops=read.cigartuples or[];ref=int(read.reference_start);query=0;matches=[];indels=[]
  for oi,(op,length)in enumerate(ops):
   if op in(0,7,8):
    # M counts aligned flank span, = is exact, X consumes span but not match.
    if op in(0,7):matches.append((ref,ref+length))
    ref+=length;query+=length
   elif op in(1,2):
    t='INS'if op==1 else'DEL'
    if t==typ and length>=50 and abs(ref-anchor)<=100:
     indels.append(dict(rid=str(read.query_name),chrom=chrom,svtype=t,start=ref,end=ref+length if op==2 else ref+1,svlen=length,query_start=query,query_end=query+length if op==1 else query,reverse=bool(read.is_reverse),CIGAR_operation_index=oi,MAPQ=int(read.mapping_quality)))
    if op==1:query+=length
    else:ref+=length
   elif op==3:ref+=length
   elif op==4:query+=length
   elif op not in(5,6):complete=False;reason='unsupported_CIGAR_operator';break
  if not complete:break
  for e in indels:
   left=e['start'];right=e['start']+e['svlen']if typ=='DEL'else e['start']
   if read.reference_start>left-100 or read.reference_end<right+100:continue
   overlap=lambda a,b:sum(max(0,min(b,y)-max(a,x))for x,y in matches)
   lm=overlap(left-100,left);rm=overlap(right,right+100)
   if min(lm,rm)<50:continue
   e.update(left_flank_aligned_bp=lm,right_flank_aligned_bp=rm,alignment_start=int(read.reference_start),alignment_end=int(read.reference_end))
   if typ=='INS':
    seq=read.query_sequence
    if seq is None or e['query_end']>len(seq):complete=False;reason='insertion_sequence_unavailable';break
    e['inserted_sequence_SHA256']=hashlib.sha256(seq[e['query_start']:e['query_end']].upper().encode()).hexdigest()
   events.append(e)
   if len(events)>2000:complete=False;reason='source_event_cap2000';break
  if not complete:break
 result=choose(events,complete,reason)
 result.update(alignments_scanned=scanned,source_alignments=source_alignments,complete_source_inventory=complete,source_members=len(members),query_window=dict(chrom=chrom,start=lo,end=hi))
 return result

_unfiltered=None
def decode_with_source(bam,proposal,row,probabilities,geometry,original_decode,check=lambda:None):
 global _unfiltered
 original=original_decode(row,probabilities,geometry)
 typ=('DEL','INS','DUP','INV','BND','NONE')[int(probabilities.argmax())]
 if typ not in('INS','DEL')or proposal.get('svtype_prior')!=typ:
  return original,dict(status='UNCHANGED',reason='network_type_not_same_source_indel')
 choice=inventory(bam,proposal,typ,check)
 if choice['status']!='SELECTED':return original,choice
 if _unfiltered is None:
  tree=ast.parse(inspect.getsource(original_decode));fn=tree.body[0]
  assert isinstance(fn.body[-1],ast.Return)and isinstance(fn.body[-1].value,ast.ListComp)
  fn.name='_source_geometry_unfiltered_decode';fn.body[-1].value=ast.Name(id='records',ctx=ast.Load())
  ns=original_decode.__globals__.copy();exec(compile(ast.fix_missing_locations(tree),'unchanged_decode_before_size_filter','exec'),ns)
  _unfiltered=ns[fn.name]
 records=_unfiltered(row,probabilities,geometry)
 if len(records)!=1:return original,dict(choice,status='UNCHANGED',reason='decoded_population_not_single_event',decoded_count=len(records))
 record=copy.copy(records[0]);g=choice['geometry']
 if record.svtype!=typ:raise AssertionError('Selected geometry cannot change network class')
 before=dict(chrom=record.chrom,start=record.start,end=record.end,svtype=record.svtype,svlen=abs(record.svlen))
 record.start=g['start'];record.end=g['end'];record.svlen=-g['svlen']if typ=='DEL'else g['svlen']
 return[record],dict(choice,original_unfiltered_geometry=before,original_filtered_output_count=len(original),geometry_changed=before!=g)
