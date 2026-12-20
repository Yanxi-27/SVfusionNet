"""Contain the existing local inventory timeout without inventing evidence."""
import ast,copy,types
def patch_source(source):
 old=" analysis=ai.classify(iv['all_structural_physical_events'],iv['endpoint_depth_molecule_IDs'],anchors,target,row['svtype_prior'],extent,event_geometry,gate,iv['complete_anchor_inventory'],iv['incomplete_reason'])"
 new=""" try:
  analysis=ai.classify(iv['all_structural_physical_events'],iv['endpoint_depth_molecule_IDs'],anchors,target,row['svtype_prior'],extent,event_geometry,gate,iv['complete_anchor_inventory'],iv['incomplete_reason'])
 except TimeoutError as error:
  if str(error)!='fixed_key_wall5s':raise
  assert not q['available'] and not q.get('emitted_by_fixed_policy',False)
  return dict(q,fresh_type_scoped_review=dict(status='UNKNOWN',reason='fixed_key_wall5s_during_classification',complete=False))"""
 assert source.count(old)==1;fixed=source.replace(old,new);ast.parse(fixed);return fixed
def contract_tests(source):
 import builtins
 oldnode=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='type_scoped_evidence')
 newnode=next(n for n in ast.parse(patch_source(source)).body if isinstance(n,ast.FunctionDef) and n.name=='type_scoped_evidence')
 q=dict(status='UNRESOLVED',available=False,emitted_by_fixed_policy=False,reason='original_INS_input_extent_unknown_or_other_allele')
 mode={'value':'ordinary'}
 def classify(*args):
  if mode['value']=='ordinary':return dict(diagnostic_status='UNRESOLVED',reason='ordinary_incomplete')
  if mode['value']=='local_timeout':raise TimeoutError('fixed_key_wall5s')
  if mode['value']=='other_timeout':raise TimeoutError('other_timeout')
  raise RuntimeError('resource_guard')
 ai=types.SimpleNamespace(original_anchors=lambda row:[100],bounded_inventory=lambda *args:({'all_structural_physical_events':[],'endpoint_depth_molecule_IDs':[],'complete_anchor_inventory':True,'incomplete_reason':None},0,lambda:None),classify=classify)
 physical=types.SimpleNamespace(evidence=lambda *args:copy.deepcopy(q),verify_receipt=lambda *args:None,event_geometry=lambda *args:None,length_matches=lambda *args:False)
 def imports(name,*args,**kwargs):
  if name=='anchor_inventory':return ai
  if name=='v13_quality_fixed_typed_molecules_week_20261009':return physical
  return builtins.__import__(name,*args,**kwargs)
 def compilefn(node):
  ns={'__builtins__':dict(vars(builtins),__import__=imports)};exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)],type_ignores=[])),'timeout_contract','exec'),ns);return ns['type_scoped_evidence']
 old,new=compilefn(oldnode),compilefn(newnode);args=(None,{'svtype_prior':'DEL'},{'svtype':'INS'},50,types.SimpleNamespace(check=lambda:None))
 assert old(*args)==new(*args)
 mode['value']='local_timeout'
 try:old(*args)
 except TimeoutError:pass
 else:raise AssertionError('Original must reproduce escaping timeout')
 result=new(*args);assert not result['available'] and not result['emitted_by_fixed_policy'] and result['fresh_type_scoped_review']['status']=='UNKNOWN'
 for m,kind in [('other_timeout',TimeoutError),('resource_guard',RuntimeError)]:
  mode['value']=m
  try:new(*args)
  except kind:pass
  else:raise AssertionError('Unrelated error must propagate')
 return dict(ordinary_result_unchanged=True,original_escaping_local_timeout_reproduced=True,repaired_local_timeout_is_UNKNOWN=True,incomplete_evidence_never_accepted=True,other_errors_and_resource_guards_propagate=True)
