"""Keep global candidate discovery separate from downstream inference sharding.

No sample names, event coordinates, truth, thresholds, or historical decisions
participate in this contract. Regional discovery remains a different method.
"""
import hashlib
import json
from pathlib import Path


class DiscoveryScopeError(ValueError):
    pass


def require_global_discovery(protocol):
    config = protocol.get('configuration', protocol.get('config'))
    if config is None:
        config = protocol.get('scope', {}).get('stage1_config')
    if not isinstance(config, dict):
        raise DiscoveryScopeError('Missing sealed Stage1 configuration')
    if config.get('regions'):
        raise DiscoveryScopeError(
            'Regional Stage1 changes CSC selection and event graph context. '
            'For whole-genome method equivalence, discover globally first and '
            'select inference shards afterwards.'
        )
    if protocol.get('truth_not_used') is False:
        raise DiscoveryScopeError('Discovery protocol reports truth use')
    return config


def write_inference_shard(proposals, source_sha256, source_records, output,
                          protocol, contigs=()):
    """Select whole source records after discovery; never recompute CSC/score.

    A successful return is required before a caller may seal or consume output.
    Original order, proposal IDs, molecule IDs and serialized values are retained.
    """
    config = require_global_discovery(protocol)
    proposals, output = Path(proposals), Path(output)
    wanted = frozenset(contigs)
    if any(not isinstance(c, str) or not c for c in wanted):
        raise DiscoveryScopeError('Contigs must be nonempty strings')
    sha = hashlib.sha256()
    with proposals.open('rb') as src:
        for block in iter(lambda: src.read(1024 * 1024), b''):
            sha.update(block)
    if sha.hexdigest() != source_sha256:
        raise DiscoveryScopeError('Global discovery content hash mismatch')
    if output.resolve() == proposals.resolve():
        raise DiscoveryScopeError('Inference shard cannot overwrite discovery')
    selected, indices, hashes = 0, [], []
    seen = 0
    with proposals.open('rb') as src, output.open('xb') as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            if not wanted or row['chrom'] in wanted:
                dst.write(line)
                indices.append(seen)
                hashes.append(hashlib.sha256(line).hexdigest())
                selected += 1
            seen += 1
    if seen != source_records:
        raise DiscoveryScopeError('Global discovery record count mismatch; shard unsealed')
    return dict(
        method_scope='global_BAM_discovery_then_inference_sharding',
        global_discovery_SHA256=source_sha256,
        global_source_records=seen, selected_records=selected,
        selected_contigs=sorted(wanted), source_indices=indices,
        original_line_SHA256=hashes,
        global_CSC_budget=config.get('csc_max_global'),
        proposal_fields_recomputed=False,
        truth_or_historical_acceptance_used=False,
    )
