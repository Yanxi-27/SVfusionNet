"""Staged V13 existing read-channel12 correction. No labels, cutoffs or new dimensions."""
import ast,inspect,textwrap,types
INPUT_SCHEMA='v13_read_alignment_residual_v1'
READ_DIM=22
CORRECTED_COLUMN=12
STRUCTURAL_GAP_MIN_BP=50
def residual_edit_fraction(read):
    """Nonstructural alignment edits; unknown NM/CIGAR keeps original input."""
    if not read.has_tag('NM') or not read.cigartuples:return None
    nm=read.get_tag('NM')
    if not isinstance(nm,int) or nm<0:return None
    all_indel=0;long_indel=0;aligned_nonSV_query=0
    for op,size in read.cigartuples:
        if not isinstance(size,int) or size<0 or op not in range(9):return None
        if op in (1,2):
            all_indel+=size
            if size>=STRUCTURAL_GAP_MIN_BP:long_indel+=size
        if op in (0,7,8) or op==1 and size<STRUCTURAL_GAP_MIN_BP:aligned_nonSV_query+=size
    if nm<all_indel or aligned_nonSV_query<=0:return None
    return min(1.0,(nm-long_indel)/aligned_nonSV_query)
def choose_residual_or_original(read,original_value):
    value=residual_edit_fraction(read)
    return original_value if value is None else value
def make_residual_feature_builder(original_feature_builder_class):
    """New subclass; original class/source/process environments remain unchanged."""
    original=original_feature_builder_class._build_read_features
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)));replacements=[]
    class ReplaceOneColumn(ast.NodeTransformer):
        def visit_Assign(self,node):
            if len(node.targets)==1:
                target=node.targets[0]
                if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='feats' and isinstance(target.slice,ast.Tuple):
                    indices=target.slice.elts
                    if len(indices)==2 and isinstance(indices[0],ast.Name) and indices[0].id=='i' and isinstance(indices[1],ast.Constant) and indices[1].value==CORRECTED_COLUMN:
                        replacements.append(ast.unparse(node.value));node.value=ast.Call(func=ast.Name(id='_v13_choose_residual_or_original',ctx=ast.Load()),args=[ast.Name(id='read',ctx=ast.Load()),node.value],keywords=[])
            return self.generic_visit(node)
    ReplaceOneColumn().visit(tree)
    if len(replacements)!=1:raise RuntimeError('Original read feature column12 must be the only assignment changed')
    tree=ast.fix_missing_locations(tree);namespace=dict(original.__globals__);namespace['_v13_choose_residual_or_original']=choose_residual_or_original
    exec(compile(tree,'<V13_residual_read_column12_new_subclass>','exec'),namespace)
    corrected=namespace[original.__name__]
    subclass=types.new_class('V13ResidualReadFeatureBuilder',(original_feature_builder_class,),exec_body=lambda ns:ns.update({'_build_read_features':corrected,'input_schema':INPUT_SCHEMA}))
    return subclass,{'input_schema':INPUT_SCHEMA,'dimensions_unchanged':READ_DIM,'only_column_changed':CORRECTED_COLUMN,'AST_assignment_replacements':1,'original_assignment':replacements[0],'original_class_unchanged':original_feature_builder_class._build_read_features is original,'unknown_NM_or_invalid_CIGAR_preserves_original_value':True,'no_read_selection_geometry_label_threshold_change':True}
