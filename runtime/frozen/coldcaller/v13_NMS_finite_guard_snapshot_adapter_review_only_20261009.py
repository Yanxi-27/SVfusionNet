"""Executable finite NMS adapter candidate; deliberately not a caller runner.

Compile two exact predicate changes into the saved actual NMS source. A new
authorized fair experiment must bind same-arm sealed evidence to each record
before calling these functions. No probability, geometry or threshold edits.
"""
import ast
import copy
import math
import typing
from v13_NMS_identity_weak_guard_review_candidate_20261009 import (
    evidence, protect_INS_dedup, protect_from_unscanned_weak_suppressor)


def bind_saved_same_arm(record, decision, receipt):
    if abs(float(record.qual)-float(decision['initial_QUAL'])) > 1e-10:
        raise ValueError('Exact current-arm initial QUAL')
    record._nms_initial_QUAL = float(record.qual)
    record._nms_same_arm_scan_decision = copy.deepcopy(decision)
    if decision['status'] == 'below_physical_scan_Q15':
        if record.qual >= 15 or receipt is not None:
            raise ValueError('Explicit unscanned same-arm identity; no other-arm receipt')
        record._nms_saved_evidence = dict(verified=False, reason='no_saved_physical_scan')
    else:
        if receipt is None or decision['hypothesis_identity'] != receipt['hypothesis_identity']:
            raise ValueError('Exact saved same-arm hypothesis identity')
        target=receipt['target_original_geometry']
        actual=dict(svtype=record.svtype,chrom=record.chrom,start=int(record.start),end=int(record.end),svlen=abs(int(record.svlen)))
        if target != actual:
            raise ValueError('Frozen output geometry unchanged')
        record._nms_saved_evidence=evidence(receipt)
    return record


def info(record):
    return dict(geometry=dict(svtype=record.svtype,chrom=record.chrom,start=record.start,
                             end=record.end,svlen=abs(record.svlen)),
                initial_QUAL=record._nms_initial_QUAL,
                support_available_and_emitted=record._nms_saved_evidence['verified'])


def protect_merge(a,b):
    return protect_INS_dedup(dict(loser=info(a),direct_winner=info(b)),a._nms_saved_evidence,b._nms_saved_evidence)


def protect_score(affected,suppressor):
    return protect_from_unscanned_weak_suppressor(dict(affected=info(affected),suppressor=info(suppressor)),
        affected._nms_saved_evidence,suppressor._nms_same_arm_scan_decision)


def compile_guarded_functions(snapshot):
    """No invocation/export/adoption occurs here; return candidate functions."""
    import numpy as np
    def function(path,name):
        tree=ast.parse(snapshot['sources'][path]['full_actual_source'])
        return copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
    dd=function('/home/xlliu/SVFusionNet_code/svfusionnet/data/vcf_utils.py','deduplicate_records')
    ss=function('/home/xlliu/SVFusionNet_code/svfusionnet/inference/pipeline.py','_type_aware_soft_nms')
    class Dedup(ast.NodeTransformer):
        hits=0
        def visit_If(self,node):
            node=self.generic_visit(node)
            if isinstance(node.test,ast.Name) and node.test.id=='same_group':
                node.test=ast.BoolOp(op=ast.And(),values=[node.test,ast.parse('not protect_merge(rec,last)',mode='eval').body]);self.hits+=1
            return node
    class Soft(ast.NodeTransformer):
        hits=0
        def visit_Assign(self,node):
            if any(ast.unparse(t)=='records[j].qual' for t in node.targets):
                self.hits+=1
                return ast.If(test=ast.parse('not protect_score(records[j],records[i])',mode='eval').body,body=[node],orelse=[])
            return node
    d,s=Dedup(),Soft();dd=d.visit(dd);ss=s.visit(ss)
    if d.hits!=1 or s.hits!=1:
        raise ValueError('Exactly the two reviewed actual-source predicate sites')
    tree=ast.fix_missing_locations(ast.Module(body=[dd,ss],type_ignores=[]))
    ns=dict(List=typing.List,SVRecord=object,np=np,protect_merge=protect_merge,protect_score=protect_score)
    exec(compile(tree,'finite_guard_review_candidate_from_pinned_actual_source','exec'),ns)
    return ns['deduplicate_records'],ns['_type_aware_soft_nms']


def candidate_nms_for_future_authorized_experiment(records,snapshot):
    """Preserve original BND canonicalization, geometry, Q30 and score formula."""
    rr=copy.deepcopy(records)
    if any(not hasattr(r,'_nms_saved_evidence') for r in rr):
        raise ValueError('Every record requires exact same-arm saved evidence binding')
    before={id(r):(r.chrom,r.start,r.end,r.svtype,r.svlen,float(r.qual)) for r in rr}
    dd,ss=compile_guarded_functions(snapshot)
    other=[r for r in rr if r.svtype!='BND'];canonical={}
    for r in rr:
        if r.svtype=='BND':
            k=tuple(sorted([(r.chrom,r.start,r.orientation),(r.mate_chrom,r.mate_pos,r.mate_orientation)]))
            if k not in canonical or r.qual>canonical[k].qual:canonical[k]=r
    final=ss(dd(other),cluster_window=500)+list(canonical.values())
    for r in final:
        c,start,end,typ,length,qual=before[id(r)]
        if (r.chrom,r.start,r.end,r.svtype,r.svlen)!=(c,start,end,typ,length) or not math.isfinite(r.qual) or r.qual>qual+1e-10:
            raise ValueError('Only original identities and current-arm QUAL reductions')
    return [r for r in final if float(f'{r.qual:.2f}')>=30]
