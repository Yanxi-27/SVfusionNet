"""Pure, sample-independent CIGAR event alternatives. No truth, model or I/O.

This is a conservative experimental candidate generator, not an adopted caller.
Geometry-compatible groups without an exact allele witness are UNKNOWN merges.
"""
import collections,hashlib,json

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def length_compatible(a,b):return min(a,b)*10>=max(1,a,b)*7

def partition(rows,check=lambda:None):
 """Complete-link bounds prevent a chain of nearby signatures spanning a locus."""
 buckets=collections.defaultdict(list);groups=[]
 for ordinal,r in enumerate(sorted(rows,key=lambda r:(r['chrom'],r['svtype'],r['start'],r['end'],r['svlen'],r['operation_key']))):
  assert r['svlen']>0 and r['source_op'] in (1,2)
  key=(r['chrom'],r['svtype']);b=r['start']//100;found=None
  for nb in (b-1,b):
   for j in buckets.get(key+(nb,),[]):
    g=groups[j]
    if r['start']-g['minstart']>100:continue
    if r['svtype']=='DEL' and max(r['end'],g['maxend'])-min(r['end'],g['minend'])>100:continue
    if not length_compatible(min(r['svlen'],g['minlen']),max(r['svlen'],g['maxlen'])):continue
    found=g;break
   if found is not None:break
  if found is None:
   found=dict(chrom=r['chrom'],svtype=r['svtype'],minstart=r['start'],maxstart=r['start'],minend=r['end'],maxend=r['end'],minlen=r['svlen'],maxlen=r['svlen'],rows=[])
   groups.append(found);buckets[key+(b,)].append(len(groups)-1)
  found['rows'].append(r);found['maxstart']=max(found['maxstart'],r['start']);found['minend']=min(found['minend'],r['end']);found['maxend']=max(found['maxend'],r['end']);found['minlen']=min(found['minlen'],r['svlen']);found['maxlen']=max(found['maxlen'],r['svlen'])
  if ordinal%1024==0:check()
 return groups

def group_identity(rows):
 names=[r['read_id'] for r in rows]
 if any(not n for n in names) or len(set(names))<2:return 'WITHHELD_SUPPORT_BELOW2'
 if len(names)!=len(set(names)):return 'WITHHELD_MULTIPLE_OPERATIONS_OR_ALIGNMENTS_PER_MOLECULE'
 return 'ONE_OPERATION_PER_MOLECULE'

def plan(operations,check=lambda:None):
 keys=[r['operation_key'] for r in operations];assert len(keys)==len(set(keys))
 by_component=collections.defaultdict(list);counts=collections.Counter();allgroups=[];splits=[];merges=[];unknown=[]
 for r in operations:
  if r['source_op'] not in (1,2):counts['non_I_D_not_represented_as_simple_indel']+=1;continue
  if r.get('component') is None:counts['source_operation_without_original_component']+=1;continue
  by_component[r['component']].append(r)
 for component,rows in sorted(by_component.items()):
  groups=partition(rows,check);counts['original_components_with_CIGAR_I_D']+=1
  counts['components_with_multiple_geometry_groups']+=len(groups)>1
  for g in groups:
   rr=g['rows'];status=group_identity(rr);counts['atomic_group|'+status]+=1
   out=dict(ID='event_'+digest(sorted(r['operation_key'] for r in rr))[:24],component=component,
    operation_keys=sorted(r['operation_key'] for r in rr),status=status,svtype=g['svtype'],chrom=g['chrom'],
    start_bounds=[g['minstart'],g['maxstart']],end_bounds=[g['minend'],g['maxend']],length_bounds=[g['minlen'],g['maxlen']],
    distinct_molecules=len({r['read_id'] for r in rr}),biological_identity='UNKNOWN')
   allgroups.append(out)
   if len(groups)>1 and status=='ONE_OPERATION_PER_MOLECULE':splits.append(dict(out,alternative_kind='split'))
   if g['svtype']=='INS':
    by_sequence=collections.defaultdict(list)
    for r in rr:
     if r.get('INS_stored_query_sequence_SHA256'):by_sequence[r['INS_stored_query_sequence_SHA256']].append(r)
    supported=[v for _,v in sorted(by_sequence.items()) if group_identity(v)=='ONE_OPERATION_PER_MOLECULE']
    if len(supported)>=2:
     counts['geometry_groups_with_multiple_exact_sequence_supported_alternatives']+=1
     for seqrows in supported:
      sk=sorted(r['operation_key'] for r in seqrows)
      splits.append(dict(out,ID='sequence_event_'+digest(sk)[:24],operation_keys=sk,
       distinct_molecules=len(seqrows),alternative_kind='split_sequence',
       identity_status='EXACT_INSERTED_SEQUENCE_WITHIN_GROUP_DISTINCT_BETWEEN_GROUPS'))
  check()
 # Cross-component unions are allowed only within the same complete-link bounds.
 # Every source molecule must have exactly one operation. Exact witnesses are
 # deliberately conservative; absence of a witness never means different alleles.
 for g in partition([r for rows in by_component.values() for r in rows],check):
  rr=g['rows'];components=sorted({r['component'] for r in rr})
  if len(components)<2:continue
  reason=group_identity(rr)
  if reason=='ONE_OPERATION_PER_MOLECULE':
   if g['svtype']=='INS':
    seqs={r.get('INS_stored_query_sequence_SHA256') for r in rr}
    reason='EXACT_INSERTED_SEQUENCE_ALL_MOLECULES' if None not in seqs and len(seqs)==1 else 'UNKNOWN_INSERTED_ALLELE_IDENTITY'
   else:
    intervals={(r['start'],r['end']) for r in rr}
    reason='EXACT_DELETED_REFERENCE_INTERVAL_ALL_MOLECULES' if len(intervals)==1 else 'UNKNOWN_SHIFTED_DELETION_ALLELE_IDENTITY'
  out=dict(ID='merge_'+digest(sorted(r['operation_key'] for r in rr))[:24],alternative_kind='merge',
   components=components,operation_keys=sorted(r['operation_key'] for r in rr),svtype=g['svtype'],chrom=g['chrom'],
   distinct_molecules=len({r['read_id'] for r in rr}),identity_status=reason,biological_identity='UNKNOWN_NOT_TRUTH_VALIDATED')
  counts['cross_component_merge|'+reason]+=1
  if reason.startswith('EXACT_'):merges.append(out)
  else:unknown.append(out)
 counts['split_alternatives']=len(splits);counts['merge_alternatives_exact_witness']=len(merges);counts['merge_hypotheses_WITHHELD']=len(unknown)
 return dict(atomic_groups=allgroups,split_alternatives=splits,merge_alternatives=merges,withheld_merge_hypotheses=unknown,counts=dict(counts))

def fixtures():
 def r(key,pos,n,read,comp=0,kind='INS',seq='s'):
  return dict(operation_key=key,chrom='chr1',start=pos,end=pos+1 if kind=='INS' else pos+n,svlen=n,read_id=read,component=comp,svtype=kind,source_op=1 if kind=='INS' else 2,INS_stored_query_sequence_SHA256=seq)
 # Two length-separated events in one original component become two outputs.
 rows=[r('a',100,50,'a'),r('b',105,55,'b'),r('c',101,500,'c'),r('d',102,520,'d')]
 p=plan(rows);assert len(p['split_alternatives'])==2
 assert plan(list(reversed(rows)))==p
 # Complete-link prevents transitive bridging; full output preserves the source.
 chain=[r('a',100,100,'a'),r('b',180,100,'b'),r('c',260,100,'c')]
 assert sorted(len(g['rows']) for g in partition(chain))==[1,2]
 two=[r('a',100,100,'a',0),r('b',101,100,'b',1)]
 assert len(plan(two)['merge_alternatives'])==1
 two[1]['INS_stored_query_sequence_SHA256']='different';assert not plan(two)['merge_alternatives'] and len(plan(two)['withheld_merge_hypotheses'])==1
 two[1]['INS_stored_query_sequence_SHA256']=None;assert not plan(two)['merge_alternatives']
 two[1]['read_id']='a';assert not plan(two)['merge_alternatives']
 dels=[r('a',100,100,'a',0,'DEL'),r('b',100,100,'b',1,'DEL')];assert len(plan(dels)['merge_alternatives'])==1
 dels[1]['start']+=1;dels[1]['end']+=1;assert not plan(dels)['merge_alternatives']
 n=r('n',100,100,'n');n['source_op']=3;assert not plan([n])['atomic_groups']
 shifted=[dict(x,start=x['start']+10000,end=x['end']+10000) for x in rows]
 assert {tuple(g['operation_keys']) for g in plan(shifted)['split_alternatives']}=={tuple(g['operation_keys']) for g in p['split_alternatives']}
 assert length_compatible(70,100) and not length_compatible(69,100)
 assert rows[0]['start']==100
 equal=[r('a',100,100,'a',seq='A'),r('b',100,100,'b',seq='A'),r('c',100,100,'c',seq='C'),r('d',100,100,'d',seq='C')]
 assert len(plan(equal)['split_alternatives'])==2 and all(x['alternative_kind']=='split_sequence' for x in plan(equal)['split_alternatives'])
 return 14
