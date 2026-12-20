"""TRAIN-only, truth-blind independent-molecule checks of cached INS extents.

The input hypothesis is the existing CIGAR-only extent, never a supervised
length. Every original row remains represented; unknown, capped and ambiguous
evidence is reported, never converted to a negative label. This job creates
machine evidence only and neither trains nor replaces the formal caller.
"""
import argparse, collections, datetime, hashlib, heapq, json, os, shutil, sys, time
from pathlib import Path

for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[name] = '1'
V = Path('/home/xlliu/SVFusionNet_work/v13')
SRC = 'hypothesis_extent_input_preparation_20261007_1'
SUP = 'TRAIN_candidate_extent_alignment_audit_20261007_1'
PREFIX = 'TRAIN_extent_CIGAR_molecules_20261007'
sys.path.insert(0, str(V/'code'))
import numpy as np
import pysam

DATASETS = {
    'original_TRAIN': V/'manifests/pilot_full_data_20261006_1/train.jsonl',
    'physical_TRAIN10': V/'manifests/physical_lowdepth_train_alignment_20261007_1/10x.aligned.train.jsonl',
    'physical_TRAIN5': V/'manifests/physical_lowdepth_train_alignment_20261007_1/5x.aligned.train.jsonl'}
APPROVED_TRAIN_BAMS = {'HG00512': '/home/xlliu/SVFusionNet_data_grch38/bam/HG00512.hifi.hg38.bam', 'HG00513': '/home/xlliu/SVFusionNet_data_grch38/bam/HG00513.hifi.hg38.bam', 'HG00514': '/home/xlliu/SVFusionNet_data_grch38/bam/HG00514.hifi.hg38.bam', 'HG00731': '/home/xlliu/SVFusionNet_data_grch38/bam/HG00731.hifi.hg38.bam', 'HG00732': '/home/xlliu/SVFusionNet_data_grch38/bam/HG00732.hifi.hg38.bam', 'SIM_train_30x_truthfirst': '/home/xlliu/SVFusionNet_work/training_v11/sim/bndfix4_20260916/train/reads_hifi_sample_20260917_30x/sim_train.bam', 'SIM_train_30x': '/home/xlliu/SVFusionNet_work/training_v11/sim/bndfix4_20260916/train/reads_hifi_sample_20260917_30x/sim_train.bam', 'SIM_train_physical_10x': '/home/xlliu/SVFusionNet_work/v13/data/physical_lowdepth_SIM_train_20261007_1/SIM_train.10x.bam', 'SIM_train_physical_5x': '/home/xlliu/SVFusionNet_work/v13/data/physical_lowdepth_SIM_train_20261007_1/SIM_train.5x.bam'}
EXPECTED = {'original_TRAIN': 166972, 'physical_TRAIN10': 2640, 'physical_TRAIN5': 2033}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()

def resources():
    ram = next(int(x.split()[1])/1048576 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    return {'available_RAM_GiB': ram, 'free_workspace_disk_GiB': shutil.disk_usage(V).free/2**30}

def safe_row(row):
    # This is the complete interface consumed by the BAM extractor.
    return {k: row[k] for k in ['chrom', 'candidate_start', 'candidate_end', 'v13_bam', 'v13_relation_key', 'sample_id']}

def independent_evidence(bam, row, extent):
    """Select only clusters compatible with the fixed BAM-derived hypothesis."""
    if extent < 30: return {'available': False, 'reason': 'unknown_BAM_extent'}
    chrom = row['chrom']; anchor = int(row['candidate_start'])
    if chrom not in bam.references: return {'available': False, 'reason': 'absent_contig'}
    anchors = list(dict.fromkeys([anchor, int(row['candidate_end'])]))
    anchors = [a for a in anchors if 0 <= a < bam.get_reference_length(chrom)]
    started = time.monotonic(); reads = {}; depth = [set() for a in anchors]; scanned = 0
    for point in anchors:
        for n, read in enumerate(bam.fetch(chrom, max(0, point-128), min(bam.get_reference_length(chrom), point+129))):
            scanned += 1
            if n >= 4000: return {'available': False, 'reason': 'record_cap', 'alignments_scanned': scanned}
            if time.monotonic()-started > 5: return {'available': False, 'reason': 'locus_wall_budget', 'alignments_scanned': scanned}
            if read.is_unmapped or read.is_secondary or read.is_duplicate or read.mapping_quality < 20: continue
            reads[(read.query_name, read.reference_start, read.is_reverse, read.is_supplementary)] = read
            for j, a in enumerate(anchors):
                if read.reference_start <= a < read.reference_end: depth[j].add(read.query_name)
    events = {}; malformed = 0
    for read in reads.values():
        # The audited extent vector was derived from CIGAR INS signatures.
        # Directly inspect those same physical signatures; SA is not needed to
        # prove that two distinct molecule IDs support that CIGAR hypothesis.
        cursor = int(read.reference_start)
        for op, length in read.cigartuples or []:
            if op == 1 and length >= 30 and anchors and min(abs(cursor-p) for p in anchors) <= 100:
                events[(read.query_name, cursor, length)] = {'read':read.query_name,'pos':cursor,'length':int(length),
                    'mapq':int(read.mapping_quality),'source':0,'reverse':bool(read.is_reverse)}
            if op in [0,2,3,7,8]:cursor += length
    if len(events) > 2000: return {'available': False, 'reason': 'complex_event_cap', 'alignments_scanned': scanned}
    all_events = list(events.values())
    compatible = [e for e in all_events if min(e['length'], extent)/max(e['length'], extent) >= .7]
    best = []; best_key = (-1, -1, -float('inf'))
    for seed in compatible:
        if time.monotonic()-started > 5: return {'available': False, 'reason': 'locus_wall_budget', 'alignments_scanned': scanned}
        unique = {}
        for e in compatible:
            if abs(e['pos']-seed['pos']) > 100 or min(e['length'], seed['length'])/max(e['length'], seed['length']) < .7: continue
            if e['read'] not in unique or e['mapq'] > unique[e['read']]['mapq']: unique[e['read']] = e
        cluster = list(unique.values()); key = (len(cluster), sum(e['mapq'] for e in cluster), -min(abs(seed['pos']-a) for a in anchors))
        if key > best_key: best = cluster; best_key = key
    support = len(best); local = max([support]+[len(d) for d in depth]); fraction = support/max(1, local)
    out = {'available': True, 'support_unique_molecules': support, 'local_depth': local, 'support_fraction': fraction,
        'raw_unique_molecules': len({e['read'] for e in all_events}), 'raw_event_count': len(all_events),
        'compatible_event_count': len(compatible), 'alignments_scanned': scanned, 'SA_parsing': 'not_required_for_CIGAR_only_extent_audit',
        'independent_of_supervised_geometry': True, 'extent_used': int(extent),
        'sufficient_independent_support': support >= 2 and fraction+1e-6 >= .15}
    if best:
        pos = int(round(float(np.median([e['pos'] for e in best]))))
        length = int(round(float(np.median([e['length'] for e in best]))))
        out.update({'BAM_cluster_start': pos, 'BAM_cluster_extent': length,
            'position_MAD': float(np.median([abs(e['pos']-pos) for e in best])),
            'length_MAD': float(np.median([abs(e['length']-length) for e in best])),
            'source_counts': dict(collections.Counter(str(e['source']) for e in best)),
            'strand_counts': [sum(not e['reverse'] for e in best), sum(e['reverse'] for e in best)]})
    return out

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--mode', choices=['preflight', 'full'], required=True)
    mode = parser.parse_args().mode; run = PREFIX+('_preflight1' if mode == 'preflight' else '_full1')
    os.nice(19); os.sched_setaffinity(0, {6}); started = time.monotonic()
    rs = resources()
    if rs['available_RAM_GiB'] < 32 or rs['free_workspace_disk_GiB'] < 30: raise RuntimeError('RAM/disk guard')
    for source in [SRC, SUP]:
        if json.loads((V/'logs'/source/'state.json').read_text())['status'] != 'COMPLETED': raise RuntimeError('Complete TRAIN cache gate')
    paths = {d: V/d/run for d in ['features', 'logs']}
    if any(p.exists() for p in paths.values()): raise RuntimeError('No overwrite')
    for p in paths.values(): p.mkdir()
    state = {'pid': os.getpid(), 'status': 'RUNNING', 'stage': 'TRAIN_only_independent_support', 'mode': mode,
        'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'CPU_affinity': [6], 'cpu_budget_max': 1,
        'shared_concurrent_CPU_slots': [6, 7], 'nice': 19, 'gpu_used': False, 'environments_modified': False,
        'HG002_read': False, 'HG00733_read': False, 'SIM_validation_read': False, 'gradient_training': False,
        'neural_inputs_from_labels': False, 'originals_and_labels_preserved': True,
        'unknown_or_ambiguous_is_not_negative': True, 'datasets': {}, 'all_source_rows_represented': 0}
    sp = paths['logs']/'state.json'
    def save():
        t = sp.with_suffix('.tmp'); t.write_text(json.dumps(state, indent=2)); t.replace(sp)
    save(); last_gate = time.monotonic(); handles = {}
    def gate():
        nonlocal last_gate
        if time.monotonic()-started > (240 if mode == 'preflight' else 10800): raise RuntimeError('Bounded audit limit; completed cache preserved')
        if time.monotonic()-last_gate < 5: return
        last_gate = time.monotonic(); r = resources()
        if r['available_RAM_GiB'] < 32 or r['free_workspace_disk_GiB'] < 30: raise RuntimeError('RAM/disk guard')
    def evidence(row, length):
        gate(); path = Path(row['v13_bam']).absolute()
        # These exact TRAIN symlinks and indexes were verified read-only. Shared
        # raw BAM targets are never written or changed by this extractor.
        if str(path) != APPROVED_TRAIN_BAMS.get(row['sample_id']) or not path.is_file() or not Path(str(path)+'.bai').is_file():
            raise RuntimeError('Verified TRAIN reference and complete index required')
        if str(path) not in handles: handles[str(path)] = pysam.AlignmentFile(str(path), 'rb', threads=1)
        return independent_evidence(handles[str(path)], safe_row(row), int(length))
    try:
        for name, manifest in DATASETS.items():
            begin = time.monotonic(); source_hash = digest(manifest)
            with np.load(V/'features'/SRC/(name+'.BAM_extent_vectors.npz'), allow_pickle=False) as z:
                keys = z['candidate_keys'].copy(); lengths = z['proposed_event_extent'].copy()
                priors = z['INS_prior'].copy(); known = z['extent_available'].copy()
                if str(z['source_manifest_SHA256']) != source_hash: raise RuntimeError('Manifest lineage SHA')
            if len(keys) != EXPECTED[name] or len(set(keys)) != len(keys): raise RuntimeError('Complete unique TRAIN vectors')
            expected_keys = set(keys[priors]); selections = collections.defaultdict(list); n = 0
            if mode == 'preflight':
                for i, line in enumerate(manifest.open()):
                    row = json.loads(line); n += 1
                    if row['v13_relation_key'] != keys[i]: raise RuntimeError('Candidate vector ordering')
                    sample = row['sample_id']
                    if sample in ['HG002', 'HG00733'] or sample.startswith('SIM_validation'): raise RuntimeError('TRAIN only')
                    if not priors[i] or not known[i]: continue
                    # Fixed hashing, without truth/label/classification selection.
                    score = -int(hashlib.sha256(str(keys[i]).encode()).hexdigest(), 16)
                    item = (score, i, safe_row(row))
                    if len(selections[sample]) < 24: heapq.heappush(selections[sample], item)
                    elif score > selections[sample][0][0]: heapq.heapreplace(selections[sample], item)
                    if i%4096 == 0: gate()
                selected = sorted((item for values in selections.values() for item in values), key=lambda x:x[1])
                iterator = ((i, row) for _, i, row in selected)
            else:
                iterator = ((i, json.loads(line)) for i, line in enumerate(manifest.open()))
            counts = collections.Counter(); category_joint = collections.Counter(); per_sample = collections.defaultdict(collections.Counter)
            # The separate, pre-existing TRAIN-only supervision sidecar is used
            # only AFTER independent extraction; never passed to evidence().
            audit = (V/'features'/SUP/(name+'.supervision_audit.jsonl')).open()
            supervision = iter(audit); current = None; seen = set(); fresh_seconds = 0
            output = paths['features']/(name+'.molecule_checks.jsonl')
            with output.open('x') as f:
                for i, row in iterator:
                    if mode == 'full':
                        n += 1
                        if row['v13_relation_key'] != keys[i]: raise RuntimeError('Candidate vector ordering')
                    sample = row['sample_id']
                    if sample in ['HG002', 'HG00733'] or sample.startswith('SIM_validation'): raise RuntimeError('TRAIN only')
                    if not priors[i]: continue
                    key = str(keys[i])
                    if key in seen: raise RuntimeError('Duplicate candidate')
                    seen.add(key); t = time.monotonic()
                    result = evidence(row, lengths[i]) if known[i] else {'available': False, 'reason': 'unknown_BAM_extent'}
                    fresh_seconds += time.monotonic()-t
                    while current is None or current['source_row_index'] < i:
                        current = json.loads(next(supervision))
                    if current['source_row_index'] != i or current['candidate_key'] != key: raise RuntimeError('Separate supervision identity')
                    category = current['audit_category']; sufficient = bool(result.get('sufficient_independent_support', False))
                    status = 'independent_support_pass' if sufficient else ('independent_support_insufficient' if result['available'] else result['reason'])
                    counts[status] += 1; category_joint[category+'|'+status] += 1; per_sample[sample][status] += 1
                    item = {'candidate_key': key, 'source_row_index': i, 'sample_id': sample,
                        'input_BAM_extent': int(lengths[i]), 'evidence': result,
                        'TRAIN_supervision_audit_category': category, 'source_label_unchanged': True,
                        'independent_BAM_check_not_a_new_training_label': True}
                    f.write(json.dumps(item)+'\n')
                    if len(seen)%128 == 0:
                        f.flush(); state['datasets'][name] = {'completed_INS_rows': len(seen), 'total_INS_rows': int(priors.sum()),
                            'counts': dict(counts), 'elapsed_seconds': time.monotonic()-begin}; save()
                    gate()
            audit.close()
            if n != EXPECTED[name] or digest(manifest) != source_hash: raise RuntimeError('Original source all rows and SHA retained')
            if mode == 'full' and seen != expected_keys: raise RuntimeError('All INS identities retained including unknown')
            state['all_source_rows_represented'] += n
            state['datasets'][name] = {'all_source_rows': n, 'total_INS_prior_rows': int(priors.sum()), 'checked_INS_rows': len(seen),
                'counts': dict(counts), 'category_support_joint': dict(category_joint),
                'per_sample': {k:dict(v) for k,v in per_sample.items()}, 'elapsed_seconds': time.monotonic()-begin,
                'BAM_check_seconds': fresh_seconds, 'source_manifest_SHA256': source_hash,
                'every_original_row_retained': True, 'input_extent_source': 'previous_CIGAR_only_vector', 'independent_support_sources': ['CIGAR_INS']}
            save()
        if state['all_source_rows_represented'] != 171645: raise RuntimeError('All original and physical training rows accounted for')
        state.update(status='COMPLETED', stage='TRAIN_support_evidence_complete_no_new_training', elapsed_seconds=time.monotonic()-started)
        save(); print(json.dumps(state))
    except BaseException as e:
        state.update(status='FAILED', error=str(e), elapsed_seconds=time.monotonic()-started); save(); raise
    finally:
        for bam in handles.values(): bam.close()

if __name__ == '__main__': main()
