"""V13 pilot schema v1: candidate-local CIGAR and same-molecule SA relations.

Only candidate geometry and indexed BAM alignments are used. Labels, matched
truth geometry, supervised svlen, and proposal confidence are never inputs.
All five SV types share the same extractor; this module does not classify SVs.
The old image/tokens/context cache remains unchanged.
"""
from __future__ import annotations
import collections, hashlib, json, math, re
import numpy as np

SCHEMA_VERSION='v13_relation_pilot_v1'
FEATURE_NAMES=(
    'cigar_insertion','cigar_deletion','sa_pair','same_reference',
    'segment_a_reverse','segment_b_reverse','query_gap_signed_log',
    'reference_gap_signed_log','query_overlap_log','reference_overlap_log',
    'reference_minus_query_gap_signed_log','anchor_a_offset',
    'anchor_b_offset','anchor_a_candidate_chrom_match','anchor_b_candidate_chrom_match',
    'segment_a_aligned_query_log','segment_b_aligned_query_log','full_query_length_log',
    'segment_a_mapq','segment_b_mapq','query_length_agreement',
    'relation_cluster_unique_read_count_log','candidate_span_log','local_unique_read_count_log')
RELATION_DIM=len(FEATURE_NAMES)
CIGAR_RE=re.compile(r'(\d+)([MIDNSHP=X])')
OPS={'M':0,'I':1,'D':2,'N':3,'S':4,'H':5,'P':6,'=':7,'X':8}

def slog(x):return math.copysign(math.log1p(abs(float(x)))/math.log1p(1000000),x) if x else 0.
def ulog(x):return math.log1p(max(0,float(x)))/math.log1p(1000000)
def countlog(x):return min(1.,math.log1p(max(0,x))/math.log1p(1000))

def candidate_identity(row,pool_fingerprint,bam_path):
    # IDs are scoped to a candidate pool, never joined by proposal_id alone.
    payload={'pool':pool_fingerprint,'bam':str(bam_path),'sample':row.get('sample_id'),
        'chrom':row['chrom'],'start':int(row['candidate_start']),'end':int(row['candidate_end']),
        'mate_chrom':row.get('mate_chrom'),'mate_pos':row.get('mate_pos'),
        'prior':row.get('svtype_prior'),'schema':SCHEMA_VERSION}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def parse_cigar(text):
    parts=CIGAR_RE.findall(text)
    if not parts or ''.join(n+o for n,o in parts)!=text:raise ValueError('Malformed SA CIGAR')
    return [(OPS[o],int(n)) for n,o in parts]

def segment(chrom,start,reverse,cigar,mapq):
    qlen=sum(n for op,n in cigar if op in (0,1,4,5,7,8));lead=0
    for op,n in cigar:
        if op not in (4,5):break
        lead+=n
    qspan=sum(n for op,n in cigar if op in (0,1,7,8));qs,qe=lead,lead+qspan
    if reverse:qs,qe=qlen-qe,qlen-qs
    if not 0<=qs<=qe<=qlen:raise ValueError('Invalid query coordinates')
    rend=start+sum(n for op,n in cigar if op in (0,2,3,7,8))
    return {'chrom':chrom,'start':int(start),'end':int(rend),'reverse':bool(reverse),
        'qs':qs,'qe':qe,'qlen':qlen,'qspan':qspan,'mapq':int(mapq)}

def segment_key(s):return (s['chrom'],s['start'],s['end'],s['reverse'],s['qs'],s['qe'])
def pair_event(a,b,rid):
    a,b=sorted((a,b),key=lambda s:(s['qs'],s['qe'],segment_key(s)))
    p1=a['start'] if a['reverse'] else a['end']
    p2=b['end'] if b['reverse'] else b['start']
    qgap=b['qs']-a['qe'];same=a['chrom']==b['chrom']
    rgap=(p2-p1)*(-1 if a['reverse'] else 1) if same else 0
    return {'source':2,'rid':rid,'a':a,'b':b,'chr1':a['chrom'],'chr2':b['chrom'],
        'pos1':p1,'pos2':p2,'qgap':qgap,'rgap':rgap,'qlen_agree':a['qlen']==b['qlen']}

def read_events(read):
    rid=read.query_name;cigar=read.cigartuples or []
    a=segment(read.reference_name,read.reference_start,read.is_reverse,cigar,read.mapping_quality)
    cursor=int(read.reference_start);events=[]
    for op,n in cigar:
        if op in (1,2) and n>=30:
            events.append({'source':0 if op==1 else 1,'rid':rid,'a':a,'b':a,
                'chr1':a['chrom'],'chr2':a['chrom'],'pos1':cursor,'pos2':cursor+(n if op==2 else 0),
                'qgap':n if op==1 else 0,'rgap':n if op==2 else 0,'qlen_agree':True})
        if op in (0,2,3,7,8):cursor+=n
    segs={segment_key(a):a};malformed=0
    if read.has_tag('SA'):
        for item in str(read.get_tag('SA')).rstrip(';').split(';'):
            fields=item.split(',')
            try:
                if len(fields)<6 or fields[2] not in ('+','-'):raise ValueError('Malformed SA')
                b=segment(fields[0],int(fields[1])-1,fields[2]=='-',parse_cigar(fields[3]),int(fields[4]))
                if b['mapq']>=10:segs[segment_key(b)]=b
            except (ValueError,KeyError):malformed+=1
    ordered=sorted(segs.values(),key=lambda s:(s['qs'],s['qe'],segment_key(s)))
    for s1,s2 in zip(ordered,ordered[1:]):events.append(pair_event(s1,s2,rid))
    return events,malformed

def candidate_anchors(row):
    # svlen in a supervised manifest is a target: NEVER read it here.
    anchors=[(str(row['chrom']),int(row['candidate_start'])),(str(row['chrom']),int(row['candidate_end']))]
    if row.get('mate_chrom') and row.get('mate_pos') is not None:
        anchors[1]=(str(row['mate_chrom']),int(row['mate_pos']))
    return anchors

def closest_anchor(chrom,pos,anchors):
    ds=[pos-p for c,p in anchors if chrom==c]
    if not ds:return 0.,False,float('inf')
    d=min(ds,key=abs);return max(-4.,min(4.,d/1024.)),True,abs(d)

def cluster_key(e):
    return (e['source'],e['chr1'],e['chr2'],e['a']['reverse'],e['b']['reverse'],
        round(e['pos1']/100),round(e['pos2']/100),round(slog(e['rgap']-e['qgap'])*20))

def extract_relations(bam,row,max_events=64,radius=1024,record_cap=1000):
    anchors=candidate_anchors(row);alignments={};truncated=False;records=0
    for chrom,pos in dict.fromkeys(anchors):
        if chrom not in bam.references:raise ValueError('Candidate chromosome absent from BAM')
        n=0;end=min(bam.get_reference_length(chrom),pos+radius+1)
        for read in bam.fetch(chrom,max(0,pos-radius),end):
            n+=1;records+=1
            if n>record_cap:truncated=True;break
            if read.is_unmapped or read.is_secondary or read.is_duplicate or read.mapping_quality<10:continue
            k=(read.query_name,read.reference_start,read.is_reverse,read.is_supplementary)
            alignments[k]=read
    reads={r.query_name for r in alignments.values()};events={};malformed=0
    for read in alignments.values():
        es,m=read_events(read);malformed+=m
        for e in es:
            d1,m1,abs1=closest_anchor(e['chr1'],e['pos1'],anchors)
            d2,m2,abs2=closest_anchor(e['chr2'],e['pos2'],anchors)
            if min(abs1,abs2)>radius:continue
            k=(e['rid'],e['source'],e['chr1'],e['chr2'],e['pos1'],e['pos2'],e['qgap'],
                e['a']['reverse'],e['b']['reverse'])
            e.update({'d1':d1,'d2':d2,'m1':m1,'m2':m2,'distance':min(abs1,abs2)})
            events[k]=e
    groups=collections.defaultdict(set)
    for e in events.values():groups[cluster_key(e)].add(e['rid'])
    ordered=sorted(events.values(),key=lambda e:(e['distance'],-min(e['a']['mapq'],e['b']['mapq']),
        hashlib.sha256(e['rid'].encode()).digest(),e['source'],e['pos1'],e['pos2']))
    # First cover distinct molecules; then retain alternate events if space remains.
    chosen=[];used=set();remaining=[]
    for e in ordered:
        if e['rid'] not in used:chosen.append(e);used.add(e['rid'])
        else:remaining.append(e)
    chosen=(chosen+remaining)[:max_events]
    data=np.zeros((max_events,RELATION_DIM),dtype=np.float32);mask=np.ones(max_events,dtype=np.bool_)
    span=abs(int(row['candidate_end'])-int(row['candidate_start']))
    for i,e in enumerate(chosen):
        a,b=e['a'],e['b'];qgap,rgap=e['qgap'],e['rgap'];src=e['source']
        data[i]=[float(src==0),float(src==1),float(src==2),float(e['chr1']==e['chr2']),
            float(a['reverse']),float(b['reverse']),slog(qgap),slog(rgap),ulog(-min(0,qgap)),
            ulog(-min(0,rgap)),slog(rgap-qgap),e['d1'],e['d2'],float(e['m1']),float(e['m2']),
            ulog(a['qspan']),ulog(b['qspan']) if src==2 else 0.,ulog(a['qlen']),
            min(a['mapq'],60)/60.,min(b['mapq'],60)/60.,float(e['qlen_agree']),
            countlog(len(groups[cluster_key(e)])),ulog(span),countlog(len(reads))]
        mask[i]=False
    return {'relations':data,'padding_mask':mask,'available':not truncated,
        'local_unique_reads':len(reads),'raw_events':len(events),'kept_events':len(chosen),
        'record_cap_hit':truncated,'alignments_scanned':records,'malformed_sa_entries':malformed}
