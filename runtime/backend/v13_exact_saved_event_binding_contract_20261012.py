"""Compare saved observed events, without reconstructing events or claiming alleles."""
import hashlib,json

def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def primary_event_id(e):
    # This is the original saved scanner's observation identity, including direction.
    fields=(e['rid'],e['source'],e['chr1'],e['chr2'],e['pos1'],e['pos2'],e['qgap'],e['rgap'],e['a']['reverse'],e['b']['reverse'])
    return sha(fields)

def independent_event_id(e):
    # Separate explicit projection, then compare the actual field values to primary.
    named=dict(queryname=e['rid'],signature_kind=e['source'],left_chromosome=e['chr1'],right_chromosome=e['chr2'],left_position=e['pos1'],right_position=e['pos2'],query_gap=e['qgap'],reference_gap=e['rgap'],left_reverse=e['a']['reverse'],right_reverse=e['b']['reverse'])
    return sha([named[k] for k in ('queryname','signature_kind','left_chromosome','right_chromosome','left_position','right_position','query_gap','reference_gap','left_reverse','right_reverse')])

def identity(e):
    a=primary_event_id(e);b=independent_event_id(e)
    assert a==b
    return a

def relation(left,right,left_ids,right_ids):
    shared=sorted(set(left)&set(right));shared_ids=sorted(set(left_ids)&set(right_ids))
    if set(left)==set(right) and left and set(left_ids)==set(right_ids):kind='equal_complete_saved_observed_event_and_molecule_sets'
    elif shared:kind='shared_exact_observed_events_partial_identity_not_same_allele_claim'
    elif shared_ids:kind='queryname_overlap_without_same_observed_event'
    else:kind='no_saved_member_overlap'
    return dict(relation=kind,shared_exact_event_IDs=shared,shared_querynames=shared_ids,full_saved_event_sets_equal=bool(left and set(left)==set(right)),full_saved_molecule_sets_equal=set(left_ids)==set(right_ids),biological_allele_identity='UNKNOWN',historical_neural_raw_membership='UNKNOWN')

def fixture_checks():
    e=dict(rid='m1',source=0,chr1='chr1',chr2='chr1',pos1=100,pos2=100,qgap=60,rgap=0,a=dict(reverse=False),b=dict(reverse=False))
    a=identity(e);assert a==identity(json.loads(json.dumps(e)))
    tests=1
    for k,v in [('rid','m2'),('source',1),('chr1','chr2'),('chr2','chr2'),('pos1',101),('pos2',101),('qgap',61),('rgap',1)]:
        z=dict(e);z[k]=v;assert a!=identity(z);tests+=1
    for k in ('a','b'):
        z=dict(e);z[k]=dict(reverse=True);assert a!=identity(z);tests+=1
    assert relation([a],[a],['m1'],['m1'])['full_saved_event_sets_equal'];tests+=1
    assert not relation([a],['different'],['m1'],['m1'])['shared_exact_event_IDs'];tests+=1
    assert relation([a,'extra'],[a],['m1','m2'],['m1'])['relation'].startswith('shared_exact');tests+=1
    assert relation([],[],[],[])['relation']=='no_saved_member_overlap';tests+=1
    return tests
