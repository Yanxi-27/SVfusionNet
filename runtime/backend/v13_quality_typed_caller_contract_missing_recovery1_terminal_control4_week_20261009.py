"""Immutable all-four-scene prerequisites and common fixed-policy caller paths."""
import json
from pathlib import Path
from v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009 import V, GROUPS, COUNTS, OUTER, sha, formal_ready, proc_record, resource_snapshot, cpu_counters, permitted_count
SCORE = 'quality_pair_scene_probabilities_resume1_missing_recovery1_week_20261009_1'
PROB_AUDIT = 'quality_pair_scene_probability_integrity_missing_recovery1_week_20261009_1'
RUN = 'quality_pair_fixed_typed_caller_missing_recovery1_week_20261009_1'
GUARD = RUN + '_guard'
ARMS = ('retained', 'legacy_quality_control', 'residual_quality_treatment')
DIAGNOSTIC = 'retained_one_support_factorial'
AUDIT_PINS = {'audit_v13_quality_four_scene_probabilities_missing_recovery1_terminal_control4_week_20261009.py': '5e4599b41ae69b643b9fcd4b41a82d8c88683a1705702a21048ee67ee1c91ab2', 'run_v13_quality_scene_probability_integrity_guard_missing_recovery1_terminal_control4_week_20261009.py': '00ce03d44d62e29aff5d50e9d0525ad2d91043ec1a2814661577d08ac77eca92'}

def completed_exited(name):
    s = json.loads((V / 'logs' / name / 'state.json').read_text())
    if s['status'] != 'COMPLETED' or any(((Path('/proc') / str(s[k])).exists() for k in ['pid', 'child_pid'] if s.get(k))):
        raise RuntimeError('Complete source and actual process exit: ' + name)

def validate_group(score, audit, group, score_sha, formal):
    if score['all_checks_passed'] is not True or score['group'] != group or score['row_count'] != COUNTS[group] or (score['formal_durable_resume_lineage'] != formal) or score['model_adopted'] or score['HG002_read'] or score['truth_read'] or score['new_gradients_or_labels'] or (not score['all_availability_outside_exact_original_probabilities']) or (not score['all_actual_whole_new_models_forward_checked']) or (not score['geometry_all_original_trace_only']):
        raise RuntimeError('Exact complete full-input probability producer')
    fields = ['all_checks_passed', 'all_original_raw_arrays_keys_relations_and_geometry_SHA_verified', 'every_original_and_both_new_whole_models_independently_forwarded', 'all_availability_outside_exact_original_probabilities']
    if any((audit[k] is not True for k in fields)) or audit['group'] != group or audit['row_count'] != COUNTS[group] or (audit['source_probability_run'] != SCORE) or (audit['source_probability_result_SHA256'] != score_sha) or (audit['formal_durable_resume_lineage'] != formal) or audit['model_adopted'] or audit['HG002_read'] or audit['truth_read'] or audit['new_gradients_or_labels']:
        raise RuntimeError('Complete independent whole-model probability audit')
    if any((float(x) > 0.0002 for x in audit['probability_max_errors'].values())):
        raise RuntimeError('Original fixed probability tolerance')

def probability_ready():
    formal = formal_ready()
    for name, digest in AUDIT_PINS.items():
        if sha(V / 'code' / name) != digest:
            raise RuntimeError('Actual corrected audit prerequisite source pins')
    lineage = {'formal': formal, 'groups': {}}
    for source, filename in [(SCORE, 'all_four_scene_probability_results.json'), (PROB_AUDIT, 'all_four_scene_probability_integrity.json')]:
        completed_exited(source + '_guard')
        path = V / 'features' / source / filename
        result = json.loads(path.read_text())
        if result['all_checks_passed'] is not True or result['four_scene_counts'] != COUNTS or result['formal_lineage'] != formal or result['model_adopted'] or result['HG002_read'] or (set(result['actual_group_results']) != set(GROUPS)):
            raise RuntimeError('All four full sources, never a completed prefix')
        lineage[source] = {'path': str(path), 'SHA256': sha(path)}
        for group, state in result['actual_group_results'].items():
            completed_exited(source + '/' + group)
            if state['status'] != 'COMPLETED' or state['row_count'] != COUNTS[group] or sha(state['result_path']) != state['result_SHA256']:
                raise RuntimeError('All actual group results complete and SHA sealed')
    for group in GROUPS:
        sp = V / 'features' / SCORE / group / 'full_scene_quality_probabilities.json'
        ap = V / 'features' / PROB_AUDIT / group / 'independent_full_scene_probabilities.json'
        validate_group(json.loads(sp.read_text()), json.loads(ap.read_text()), group, sha(sp), formal)
        lineage['groups'][group] = {'score_path': str(sp), 'score_SHA256': sha(sp), 'audit_path': str(ap), 'audit_SHA256': sha(ap)}
    return lineage

def group_paths(group):
    wg = 'wholegenome_lowdepth_20261007_1'
    common = {'group': group, 'sample': 'HG00733', 'count': COUNTS[group], 'truth': V / 'calls/full_warmup_20261007_recovery2/truth_full.vcf.gz', 'truth_count': 23205, 'reference': '/home/xlliu/SVFusionNet_data_grch38/ref/GRCh38.fa'}
    if group.startswith('wholegenome_'):
        level = group.split('_')[-1]
        common.update(manifest=V / 'manifests' / wg / (level + '.call.jsonl'), trace=V / 'features' / wg / level / ('V13_' + level + '_existing_fraction015_q30.predictions.npz'), bam=V / 'data' / wg / ('HG00733.' + level + '.bam'))
    elif group == 'HG00733_native':
        common.update(manifest=V / 'manifests/pilot_call_data_20261007_parallel1/call_HG00733.jsonl', trace=V / 'features/scoring_trace_20261007_1/HG00733.all150k.predictions.npz', bam=Path('/home/xlliu/SVFusionNet_data_grch38/bam/HG00733.hifi.hg38.bam'))
    elif group == 'SIM_validation':
        sim = V.parent / 'training_v11/sim/bndfix4_20260916/validation'
        common.update(sample='SIM_validation', manifest=V / 'manifests/chain_output_audit_20261007_1/call_SIM_validation.chain.jsonl', trace=V / 'features/repaired_export_verification_20261007_1/SIM_validation.trace.npz', bam=sim / 'reads_hifi_sample_20260917_30x/sim_validation.bam', reference=str(sim / 'sim_base.fa'), truth_count=506, truth=V / 'calls/sim_validation_full_pool_audit_20261007_1/DEL_INS.truth.vcf.gz')
    else:
        raise ValueError('One of the four fixed development groups')
    common['retained'] = V / 'features/readout_only_conditioned_evaluation_20261007_1' / (group + '.retained.probabilities.npz')
    return common
