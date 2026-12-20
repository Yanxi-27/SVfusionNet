"""Fresh BAM -> frozen baseline VCF, with all new outputs under one paper root.

No old candidate/prediction/VCF or benchmark is an input. This is a generic
integration entry; its existence alone is not evidence of HG002 accuracy.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

B = Path(__file__).resolve().parent
LEGACY = Path('/home/xlliu/SVFusionNet_work/v13')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def pin(path):
    return dict(path=str(path), SHA256=sha(path))


def load(ref):
    assert sha(ref['path']) == ref['SHA256'], ref['path']
    return json.loads(Path(ref['path']).read_text())


def seal(path, obj):
    with Path(path).open('x') as stream:
        json.dump(obj, stream, indent=2)
    return pin(path)


def stat(path):
    p = Path(path); s = p.stat()
    return dict(resolved_path=str(p.resolve()), dev=s.st_dev, inode=s.st_ino,
                size=s.st_size, mtime_ns=s.st_mtime_ns)


def bam_index(path):
    p = Path(path)
    for index in (Path(str(p) + '.bai'), p.with_suffix('.bai'), Path(str(p) + '.csi'), p.with_suffix('.csi')):
        if index.is_file():
            return index.resolve()
    raise ValueError('No existing BAM BAI/CSI index: ' + str(path))


def safe_run(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', value):
        raise ValueError('Run must be one simple directory name')
    return value


def adapted_source(name, raw, work):
    """Only root, index, metadata, guard and owned-cleanup changes are allowed."""
    text = raw.decode('utf-8')
    text = text.replace(str(LEGACY), str(work))
    if name == 'unified_entry.py':
        index = "BAM_index=rt.sha(a.bam+'.bai')"
        assert text.count(index) == 1
        text = text.replace(index, "BAM_index=rt.sha(os.environ['SVF_BAM_INDEX'])")
        text = text.replace('development_sample=True', "development_sample=(a.sample!='HG002')")
        text = text.replace('sample=a.sample,one_external_entry=True', "sample=a.sample,HG002_read=(a.sample=='HG002'),one_external_entry=True")
        anchor = " except BaseException as e:\n  save(status='FAILED'"
        assert text.count(anchor) == 1
        text = text.replace(anchor, " except BaseException as e:\n  from cold_runtime_support import terminate_children\n  terminate_children()\n  save(status='FAILED'", 1)
    elif name == 'coldstart_common.py':
        assert text.count('HG002_read=False') == 1
        text = text.replace('HG002_read=False', "HG002_read=(os.environ['SVF_SAMPLE']=='HG002')")
    elif name == 'coldcaller_runtime.py':
        from late_inventory_timeout_repair_20261021 import patch_source
        text = patch_source(text)
        assert text.count('HG002_read=False') == 1
        text = text.replace('HG002_read=False', "HG002_read=(sample=='HG002')")
    elif name == 'v13_HG00733_streaming_inputs_20261020.py' and sys.version_info < (3, 8):
        # These exact checkpoints are SHA-pinned before this source is prepared.
        # torch 1.10 lacks weights_only; the loaded state and CPU device stay fixed.
        assert text.count(',weights_only=True') == 2
        text = text.replace(',weights_only=True', '')
    elif name == 'v13_NMS_finite_guard_snapshot_adapter_review_only_20261009.py' and sys.version_info < (3, 9):
        # Compare AST structure without unparse (added in Python 3.9). The
        # assignment target is parsed in Store context, exactly like node.targets.
        old = "ast.unparse(t)=='records[j].qual'"
        new = "ast.dump(t)==ast.dump(ast.parse('records[j].qual=0').body[0].targets[0])"
        assert text.count(old) == 1
        text = text.replace(old, new)
    # The resource class cannot bootstrap itself while it is being imported.
    if name in ('unified_entry.py', 'portable_stage1.py', 'coldcaller_runtime.py'):
        text = 'from cold_runtime_support import install_process\ninstall_process()\n' + text
    compile(text, name, 'exec')
    return text.encode('utf-8')


def check_sources(bundle, manifest):
    for name, digest in manifest['files'].items():
        if Path(name).name != name or sha(bundle / name) != digest:
            raise ValueError('Frozen caller source changed: ' + name)
    for path, digest in manifest['external_checkpoint_pins'].items():
        if sha(path) != digest:
            raise ValueError('Frozen caller checkpoint changed: ' + path)
    for path, digest in manifest['baseline_postprocessing_source_pins'].items():
        if sha(path) != digest:
            raise ValueError('Frozen baseline postprocessing source changed: ' + path)


def prepare_runtime(root, directory, bundle, manifest):
    from cold_runtime_support import within
    if directory.exists() or directory.is_symlink():
        raise ValueError('Run already exists; keep old outputs and use a fresh run')
    if not within(directory, root):
        raise ValueError('Output directory escaped paper root')
    directory.mkdir(mode=0o700)
    work = directory / 'cold_work'; work.mkdir()
    runtime = directory / 'adapted_runtime'; runtime.mkdir()
    for name in ('features', 'logs', 'calls', 'tmp', 'cache'):
        (work / name).mkdir()
    # These links provide read-only inputs by the write audit, never output roots.
    for name in ('code', 'checkpoints'):
        (work / name).symlink_to(LEGACY / name, target_is_directory=True)
    changes = {}
    for name in manifest['files']:
        raw = (bundle / name).read_bytes()
        converted = adapted_source(name, raw, work) if name.endswith('.py') else raw
        with (runtime / name).open('xb') as out:
            out.write(converted)
        changes[name] = dict(original_SHA256=manifest['files'][name], adapted_SHA256=sha(runtime / name))
    for name in ('cold_runtime_support.py', 'resource_snapshot_fast_20261102.py', 'tmpfs_physical_input_guard.py'):
        with (runtime / name).open('xb') as out:
            out.write((B / name).read_bytes())
    seal(directory / 'runtime_adaptation.json', dict(files=changes, new_output_root=str(work),
          only_root_index_metadata_resource_and_cleanup_adapted=False, original_sources_changed=False, local_timeout_containment='historical UNKNOWN containment plus shared project snapshot on original 2s Runtime cadence; force refreshes; tmpfs identity/bytes and thread1 checked every call'))
    return work, runtime


def baseline_outputs(directory, runtime, cold_ref, sample, bam):
    """The historical control arm: shard ID prefix + same export + DI subset.

    stage1_dedup identity_fix's *control* asserts semantic equality with the raw
    cold VCF; its new candidate 'repair' arm is deliberately not this baseline.
    No evaluator/main from either historical file is imported or executed.
    """
    import pysam
    sys.path[:0] = [str(runtime), str(LEGACY / 'code'), '/home/xlliu/SVFusionNet_code']
    from svfusionnet.data.vcf_utils import SVRecord
    from v13_HG00733_reciprocal_export_20261020 import reciprocal_vcf
    cold = load(cold_ref)
    assert cold['all_checks_passed'] and cold['whole_genome_complete']
    assert not cold['truth_read'] and not cold['historical_decision_cache_read']
    assert sha(cold['VCF']['path']) == cold['VCF']['SHA256']
    protocol = load(cold['protocol'])
    assert protocol['inputs']['BAM'] == stat(bam)
    rows = []; bnds = {}
    for index, ref in enumerate(cold['shard_roots']):
        shard = load(ref); accepted = shard['accepted_events']
        assert shard['all_branches_recomputed_from_BAM'] and not shard['truth_read'] and not shard['historical_decision_cache_read']
        assert sha(accepted['path']) == accepted['SHA256']
        with gzip.open(accepted['path'], 'rt') as stream:
            for line in stream:
                r = SVRecord(**json.loads(line)); r.id = 'shard' + str(index) + '_' + r.id
                if r.svtype == 'BND':
                    key = tuple(sorted(((r.chrom, r.start, r.orientation), (r.mate_chrom, r.mate_pos, r.mate_orientation))))
                    if key not in bnds or r.qual > bnds[key].qual:
                        bnds[key] = r
                else:
                    rows.append(r)
    rows.extend(bnds.values())
    full = directory / 'control.five_types.vcf'
    reciprocal_vcf(rows, full, protocol['inputs']['reference']['resolved_path'], sample)
    pysam.tabix_compress(str(full), str(full) + '.gz', force=False)
    pysam.tabix_index(str(full) + '.gz', preset='vcf', force=False)
    full_gz = Path(str(full) + '.gz')
    di = directory / 'control.DEL_INS.vcf'; count = 0
    with pysam.VariantFile(str(full_gz)) as source:
        assert list(source.header.samples) == [sample]
        with pysam.VariantFile(str(di), 'w', header=source.header) as output:
            for r in source:
                typ = r.info.get('SVTYPE')
                if isinstance(typ, tuple): typ = typ[0]
                if typ in ('INS', 'DEL'):
                    output.write(r); count += 1
    pysam.tabix_compress(str(di), str(di) + '.gz', force=False)
    pysam.tabix_index(str(di) + '.gz', preset='vcf', force=False)
    def semantics(path):
        with pysam.VariantFile(str(path)) as source:
            return collections.Counter((r.chrom, r.start, r.stop, r.info.get('SVTYPE'), tuple(r.alleles), round(r.qual or 0, 2), str(r.info.get('SVLEN')), str(r.info.get('SUPPORT'))) for r in source)
    assert semantics(full_gz) == semantics(cold['VCF']['path'])
    bnd_records = {}
    with pysam.VariantFile(str(full_gz)) as source:
        for r in source:
            if r.info.get('SVTYPE') == 'BND':
                assert r.id not in bnd_records
                bnd_records[r.id] = r.copy()
    def scalar(value): return value[0] if isinstance(value, tuple) and len(value) == 1 else value
    assert len(bnd_records) % 2 == 0
    for rid, r in bnd_records.items():
        mate_id = scalar(r.info.get('MATEID'))
        assert mate_id in bnd_records and scalar(bnd_records[mate_id].info.get('MATEID')) == rid
        hit = re.search(r'[\[\]]([^\[\]]+):(\d+)[\[\]]', r.alts[0])
        mate = bnd_records[mate_id]
        assert hit and hit.group(1) == mate.chrom and int(hit.group(2)) == mate.pos
    receipt = dict(sample=sample, BAM=stat(bam), control=pin(str(di) + '.gz'),
        full_control=pin(full_gz), cold_start_receipt=cold_ref,
        truth_read=False, all_checks_passed=True, whole_genome_complete=True,
        baseline_definition='frozen weights and caller with recorded historical local-timeout containment; historical control export and INS/DEL subset',
        no_stage1_repair_arm_adopted=True, original_raw_five_type_semantics_preserved=True,
        control_records=count, historical_decision_cache_read=False, BND_reciprocal_pairs=len(bnd_records)//2, BND_MATEID_and_coordinates_mutual=True)
    return seal(directory / 'baseline_receipt.json', receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'run', 'bam', 'reference', 'sample'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--cpu', type=int, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--volatile-scope')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args(); safe_run(a.run)
    if not 1 <= a.workers <= 4 or not a.sample or any(c.isspace() for c in a.sample):
        raise ValueError('Invalid workers or sample')
    root_arg = Path(a.root)
    root = root_arg.resolve()
    if not root.is_dir() or root_arg.is_symlink() or root.parent != LEGACY / 'experiments':
        raise ValueError('Paper root must already be a real new folder directly under verified experiments')
    if not a.bam or not Path(a.bam).is_file() or not Path(a.reference).is_file():
        raise ValueError('Existing BAM and reference are required')
    index = bam_index(a.bam); bam_before = stat(a.bam); reference_before = stat(a.reference)
    assert Path(a.reference + '.fai').is_file()
    frozen = root / 'frozen'; manifest = json.loads((frozen / 'coldcaller_manifest.json').read_text())
    check_sources(frozen / 'coldcaller', manifest)
    volatile = Path(a.volatile_scope) if a.volatile_scope else frozen / 'volatile_scope.json'
    assert volatile.is_file(), 'Sealed retained tmpfs scope is required'
    if a.preflight_only:
        parent = root / 'preflight'; parent.mkdir(exist_ok=True)
        label = 'cold_' + a.run + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    else:
        parent = root / 'runs'; parent.mkdir(exist_ok=True); label = a.run
    directory = parent / label
    work, runtime = prepare_runtime(root, directory, frozen / 'coldcaller', manifest)
    internal_run = a.run if a.run.startswith('unified_WG_') else 'unified_WG_' + a.run
    for name in ('features', 'logs'):
        (work / name / internal_run).mkdir()
    sys.dont_write_bytecode = True
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', TMPDIR=str(work / 'tmp'), XDG_CACHE_HOME=str(work / 'cache'),
        TORCH_HOME=str(work / 'cache'), SVF_PAPER_ROOT=str(root), SVF_LEGACY_ROOT=str(LEGACY),
        SVF_VOLATILE_SCOPE=str(volatile), SVF_SAMPLE=a.sample, SVF_BAM_INDEX=str(index), SVF_ADAPTED_RUNTIME=str(runtime))
    # Metadata checks use explicit index; create a local input alias so downstream
    # pysam constructors that infer `<bam>.bai` never modify the shared input.
    inputs = directory / 'inputs'; inputs.mkdir()
    local_bam = inputs / 'input.bam'; local_bam.symlink_to(Path(a.bam).resolve())
    local_index = inputs / ('input.bam.csi' if index.suffix == '.csi' else 'input.bam.bai'); local_index.symlink_to(index)
    env['SVF_BAM_INDEX'] = str(local_index)
    os.environ.update(env)
    sys.path[:0] = [str(runtime), str(LEGACY / 'code')]
    from cold_runtime_support import install_process, terminate_children
    install_process()
    from v13_physical_runtime_no_global_deadline_20261017 import Runtime
    rt = Runtime(None, 8); os.sched_setaffinity(0, {a.cpu})
    import pysam
    with pysam.AlignmentFile(str(local_bam), 'rb', index_filename=str(local_index), threads=1) as f:
        assert f.has_index()
        lengths = {line.split('\t')[0]: int(line.split('\t')[1]) for line in Path(a.reference + '.fai').read_text().splitlines()}
        assert all(lengths.get(c) == n for c, n in zip(f.references, f.lengths))
    if a.preflight_only:
        receipt = seal(directory / 'receipt.json', dict(status='PREFLIGHT_ONLY_COMPLETE', prediction=False,
            truth_read=False, sample=a.sample, HG002_read=a.sample == 'HG002', BAM=bam_before,
            reference=reference_before, source_hashes_verified=True, checkpoint_hashes_verified=True,
            retained_tmpfs_guard_passed=True, all_new_outputs_inside_paper_root=True,
            whole_genome_cold_inference_validated=False))
        print(json.dumps(receipt)); return
    cmd = [sys.executable, '-B', '-u', str(runtime / 'unified_entry.py'), '--run', internal_run,
           '--bam', str(local_bam), '--reference', a.reference, '--sample', a.sample,
           '--cpu', str(a.cpu), '--workers', str(a.workers)]
    state = dict(status='RUNNING', phase='fresh_BAM_to_frozen_baseline', sample=a.sample,
                 HG002_read=a.sample == 'HG002', truth_read=False, command=cmd)
    def save(**changes):
        state.update(changes, actual_UTC=datetime.now(timezone.utc).isoformat())
        tmp = directory / 'state.tmp.json'; tmp.write_text(json.dumps(state, indent=2)); tmp.replace(directory / 'state.json')
    save()
    try:
        with (directory / 'cold.stdout.log').open('xb') as out, (directory / 'cold.stderr.log').open('xb') as err:
            child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd=str(work), env=env, start_new_session=True)
            while child.poll() is None:
                rt.check(); time.sleep(2)
        assert child.returncode == 0, 'Cold caller failed; inspect preserved cold.stderr.log'
        cold_state = json.loads((work / 'logs' / internal_run / 'state.json').read_text())
        assert cold_state['status'] == 'WHOLE_GENOME_COLD_OUTPUT_COMPLETE'
        assert stat(a.bam) == bam_before and stat(a.reference) == reference_before
        result = baseline_outputs(directory, runtime, cold_state['receipt'], a.sample, a.bam)
        save(status='COMPLETE', phase='fresh_baseline_sealed_before_truth', receipt=result)
        print(json.dumps(result))
    except BaseException as error:
        terminate_children(); save(status='FAILED', error=str(error), traceback=traceback.format_exc(), partials_preserved=True)
        raise


if __name__ == '__main__':
    main()
