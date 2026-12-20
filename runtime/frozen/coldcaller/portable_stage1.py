"""Fresh global BAM discovery, followed by optional downstream inference sharding.

The sealed run scope supplies BAM, reference, sample and inference_contigs.
No historical proposals, accepted calls, or truth are inference inputs.
"""
import dataclasses
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from coldstart_common import Job, V
from global_discovery_contract import require_global_discovery, write_inference_shard


def main():
    j = Job(sys.argv[1], sys.argv[2])
    scope = j.rt.load(V/'logs'/(j.run+'.scope.json'))
    sample = scope['sample']
    bam, reference = Path(scope['BAM']), Path(scope['reference'])
    if not sample or not bam.is_file() or not reference.is_file():
        raise ValueError('Explicit existing BAM/reference and sample are required')
    opened, forbidden = set(), []

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if flags & (os.O_WRONLY | os.O_RDWR):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if any(base == p or base in p.parents for base in [(V/x).resolve() for x in ('features', 'calls', 'manifests', 'evaluation', 'logs')]):
            if not any(base == p or base in p.parents for base in (j.F.resolve(), j.L.resolve())):
                forbidden.append(str(p))
                raise PermissionError('Fresh discovery forbids historical data: '+str(p))
        opened.add(str(p))

    sys.addaudithook(audit)
    try:
        import svfusionnet.stage1.sage_lite as sage
        j.gate('fresh_global_BAM_discovery', True)
        cfg = sage.SageLiteConfig(max_candidates=1000000, regions=(),
                                  cache_dir=None, force_rebuild=False,
                                  include_depth_signatures=False)
        protocol = dict(configuration=dataclasses.asdict(cfg), sample=sample,
                        BAM=str(bam), reference=str(reference), truth_not_used=True,
                        inference_contigs=scope.get('inference_contigs', []),
                        method_scope='global_BAM_discovery_then_inference_sharding')
        require_global_discovery(protocol)
        pr = j.rt.seal(j.F/'protocol.json', protocol)
        extract = sage._extract_chunk_signatures

        def checked_extract(*args, **kwargs):
            j.gate('fresh_global_BAM_chunks')
            result = extract(*args, **kwargs)
            j.guard_output()
            return result

        sage._extract_chunk_signatures = checked_extract
        start = time.monotonic()
        full = j.F/'fresh.global.proposals.jsonl'
        assert not full.exists()
        proposals = sage.generate_proposals_sage_lite(str(bam), cfg, save_path=str(full))
        if len(proposals) >= cfg.max_candidates:
            raise RuntimeError('Discovery reached the candidate cap; equivalence is unverified')
        global_ref = dict(path=str(full), SHA256=j.rt.sha(full), records=len(proposals))
        del proposals
        shard = j.F/'fresh.proposals.jsonl'
        contract = write_inference_shard(full, global_ref['SHA256'], global_ref['records'],
                                         shard, protocol, scope.get('inference_contigs', ()))
        mapping = j.rt.seal(j.F/'inference_shard_contract.json', contract)
        root = j.rt.seal(j.F/'fresh_stage1_complete.json', dict(
            all_checks_passed=True, **protocol,
            proposals=dict(path=str(shard), SHA256=j.rt.sha(shard), records=contract['selected_records']),
            global_discovery=global_ref, protocol=pr, shard_contract=mapping,
            seconds=time.monotonic()-start, sources={str(Path(sage.__file__)): j.rt.sha(sage.__file__)},
            truth_read=False, old_candidates_read=False, historical_decision_cache_read=False,
            opened_input_paths=sorted(opened), forbidden_read_attempts=forbidden,
            complete_best_caller_reproduced=False))
        j.save(status='STAGE1_COMPLETE', receipt=root, candidate_count=contract['selected_records'],
               global_candidate_count=global_ref['records'], all_branch_coldstart_complete=False)
    except BaseException as e:
        j.save(status='FAILED', error=str(e), traceback=traceback.format_exc(), forbidden_read_attempts=forbidden)
        raise


if __name__ == '__main__':
    main()
