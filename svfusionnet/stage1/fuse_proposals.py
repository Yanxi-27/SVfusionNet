from __future__ import annotations

from collections import Counter

from .schema import Proposal, Signature


def _dominant_type(signatures: list[Signature]) -> str:
    indel_counts = Counter(
        sig.svtype_hint for sig in signatures if sig.kind == "indel" and sig.svtype_hint in {"DEL", "INS"}
    )
    if indel_counts:
        return indel_counts.most_common(1)[0][0]

    depth_counts = Counter(
        sig.svtype_hint for sig in signatures if sig.kind == "depth" and sig.svtype_hint in {"DEL", "DUP"}
    )
    if depth_counts:
        return depth_counts.most_common(1)[0][0]

    connectivity_hints = [str(sig.metadata.get("connectivity_hint")) for sig in signatures]
    inv_count = sum(1 for hint in connectivity_hints if hint == "INV")
    bnd_count = sum(1 for hint in connectivity_hints if hint == "BND")
    split_mate_count = sum(1 for sig in signatures if sig.kind == "split_mate")
    split_like_count = sum(1 for sig in signatures if sig.kind in {"split", "supplementary", "split_mate"})

    if inv_count >= 2 or (inv_count >= 1 and split_mate_count >= 1):
        return "INV"
    if bnd_count >= 3 and (split_mate_count >= 1 or split_like_count >= 4):
        return "BND"

    counts = Counter(sig.svtype_hint for sig in signatures if sig.svtype_hint in {"DEL", "INS", "DUP"})
    return counts.most_common(1)[0][0] if counts else "UNK"


def _orientation_pattern(signatures: list[Signature]) -> str:
    counts = Counter(sig.orientation for sig in signatures if sig.orientation != ".")
    if not counts:
        return "."
    if len(counts) > 1:
        return "MIXED"
    return counts.most_common(1)[0][0]


def _median_int(values: list[int]) -> int | None:
    if not values:
        return None
    values = sorted(values)
    return values[len(values) // 2]


def _fuse_signatures(signatures: list[Signature], proposal_id: str) -> Proposal:
    if not signatures:
        raise ValueError("cannot fuse an empty signature set")

    chrom = Counter(sig.chrom for sig in signatures).most_common(1)[0][0]

    local_signatures = [sig for sig in signatures if sig.chrom == chrom]
    start = min(sig.start for sig in local_signatures)
    end = max(sig.end for sig in local_signatures)
    if end <= start:
        end = start + 1

    kind_counts = Counter(sig.kind for sig in signatures)
    split_like_count = int(
        kind_counts.get("split", 0) + kind_counts.get("supplementary", 0) + kind_counts.get("split_mate", 0)
    )
    evidence_sources = sorted(kind_counts.keys())
    mapq_mean = float(sum(sig.mapq for sig in signatures) / max(1, len(signatures)))
    depth_values = [sig.depth_mean for sig in signatures if sig.depth_mean > 0]
    depth_mean = float(sum(depth_values) / max(1, len(depth_values))) if depth_values else 0.0
    depth_shift = float(max((sig.depth_shift for sig in signatures), default=0.0))
    depth_ratios = [float(sig.metadata.get("depth_ratio", 0.0)) for sig in signatures if sig.kind == "depth"]
    depth_ratio = float(max(depth_ratios)) if depth_ratios else 0.0
    low_confidence = any(bool(sig.metadata.get("low_confidence", False)) for sig in signatures)
    indel_lengths = [
        abs(float(sig.metadata.get("svlen", 0.0)))
        for sig in signatures
        if sig.kind == "indel" and sig.metadata.get("svlen")
    ]
    svlen = float(_median_int(indel_lengths)) if indel_lengths else 0.0
    dominant = _dominant_type(signatures)
    indels = [sig for sig in local_signatures if sig.kind == "indel" and sig.svtype_hint == dominant]
    if indels:
        start = _median_int([sig.start for sig in indels])
        end = _median_int([sig.end for sig in indels])
        svlen = float(_median_int([abs(int(sig.metadata.get("svlen", sig.end - sig.start))) for sig in indels]))
    read_ids = {sig.read_id for sig in signatures if sig.read_id is not None}
    support_count = len(read_ids) if read_ids else int(sum(max(1.0, sig.support) for sig in signatures))
    support_fraction = float(support_count / max(1.0, depth_mean))
    orientation_pattern = _orientation_pattern(signatures)

    return Proposal(
        proposal_id=proposal_id,
        chrom=chrom,
        start=start,
        end=end,
        breakpoint_interval=(start, end),
        svtype_prior=_dominant_type(signatures),
        support_count=support_count,
        support_fraction=support_fraction,
        depth_shift=depth_shift,
        clip_count=int(kind_counts.get("softclip", 0)),
        split_count=split_like_count,
        indel_count=int(kind_counts.get("indel", 0)),
        orientation_pattern=orientation_pattern,
        mapq_mean=mapq_mean,
        evidence_sources=evidence_sources,
        confidence_score=0.0,
        uncertainty_score=1.0,
        member_read_ids=sorted(read_ids),
        evidence={
            "softclip": float(kind_counts.get("softclip", 0)),
            "split": float(split_like_count),
            "indel": float(kind_counts.get("indel", 0)),
            "depth_shift": depth_shift,
            "depth_mean": depth_mean,
            "depth_ratio": depth_ratio,
            "low_confidence": float(low_confidence),
            "svlen": svlen,
            "mapq_mean": mapq_mean,
            "strand_imbalance": 0.0 if orientation_pattern in {".", "MIXED"} else 1.0,
            "support_fraction": support_fraction,
            "clip_count": float(kind_counts.get("softclip", 0)),
            "split_count": float(split_like_count),
            "indel_count": float(kind_counts.get("indel", 0)),
            "confidence_score": 0.0,
            "uncertainty_score": 1.0,
        },
    )


def fuse_clusters_to_proposals(clusters: list[list[Signature]]) -> list[Proposal]:
    proposals: list[Proposal] = []
    for idx, cluster in enumerate(clusters):
        proposals.append(_fuse_signatures(cluster, f"proposal_{idx:07d}"))
    return proposals


def _collapse_unresolved_to_local_breakend(proposal: Proposal, signatures: list[Signature]) -> None:
    local = [s for s in signatures if s.kind in {"split", "supplementary"}] or signatures
    chrom = Counter(s.chrom for s in local).most_common(1)[0][0]
    pos = _median_int([s.start for s in local if s.chrom == chrom])
    proposal.chrom = chrom
    proposal.start = int(pos)
    proposal.end = int(pos) + 1
    proposal.breakpoint_interval = (proposal.start, proposal.end)
    proposal.mate_chrom = proposal.mate_pos = proposal.mate_orientation = None
    proposal.evidence["svlen"] = 0.0


def fuse_event_region(
    signatures: list[Signature],
    *,
    proposal_id: str,
    merge_distance: int = 150,
) -> Proposal:
    proposal = _fuse_signatures(signatures, proposal_id)

    chroms = sorted({sig.chrom for sig in signatures})
    if len(chroms) <= 1:
        # Keep genuine long DEL/DUP/INV geometry; length alone is not evidence
        # of a bad event. A BND without a represented mate is unresolved.
        if proposal.svtype_prior == "BND":
            proposal.complex_event = True
            proposal.needs_assembly = True
            proposal.svtype_prior = "UNK"
            _collapse_unresolved_to_local_breakend(proposal, signatures)
        return proposal

    if len(chroms) >= 3:
        proposal.complex_event = True
        proposal.needs_assembly = True
        # A component touching three or more contigs is an unresolved rearrangement,
        # regardless of an INV hint from one of its reads.  Keeping INV here would make
        # the downstream matcher treat a multi-breakend hub as a clean two-end inversion.
        proposal.svtype_prior = "UNK"
        _collapse_unresolved_to_local_breakend(proposal, signatures)
        return proposal

    # exactly two chroms: attempt a clean BND typing
    split_chroms = {sig.chrom for sig in signatures if sig.kind == "split"}
    mate_sigs = [sig for sig in signatures if sig.kind == "split_mate"]
    mate_chroms = {sig.chrom for sig in mate_sigs}

    # A reciprocal BND is represented by two primary views.  Consequently both
    # chromosomes contain split signatures and split_mate signatures.  The old
    # one-directional check rejected this valid shape because it required exactly
    # one split chromosome and exactly one mate chromosome.
    if split_chroms == set(chroms) and mate_chroms == set(chroms):
        reciprocal_ok = True
        for local_chrom, remote_chrom in ((chroms[0], chroms[1]), (chroms[1], chroms[0])):
            local_splits = [sig for sig in signatures if sig.kind == "split" and sig.chrom == local_chrom]
            remote_mates = [
                sig
                for sig in mate_sigs
                if sig.chrom == remote_chrom and sig.metadata.get("mate_chrom") == local_chrom
            ]
            if not local_splits or not remote_mates:
                reciprocal_ok = False
                break
            # Some aligners emit a supplementary/SA record with both ends soft-clipped.
            # The extractor conservatively drops that ambiguous side, so requiring every
            # split to have a counterpart would reject an otherwise valid low-coverage
            # reciprocal event.  Require at least one independently consistent read in
            # each direction instead; the component-level chrom/position/size checks
            # below still prevent a one-sided or broad repeat hub from becoming BND.
            has_reciprocal_read = any(
                mate_sig.read_id == split_sig.read_id
                and mate_sig.metadata.get("local_endpoint_side") == split_sig.metadata.get("breakend_side")
                and mate_sig.metadata.get("local_endpoint_pos") is not None
                and abs(int(mate_sig.metadata["local_endpoint_pos"]) - split_sig.start) <= merge_distance
                for split_sig in local_splits
                for mate_sig in remote_mates
            )
            if not has_reciprocal_read:
                reciprocal_ok = False
                break
            if not reciprocal_ok:
                break

        split_positions = {
            chrom: [sig.start for sig in signatures if sig.kind == "split" and sig.chrom == chrom]
            for chrom in chroms
        }
        reciprocal_spans_ok = all(
            positions and max(positions) - min(positions) <= 2 * merge_distance
            for positions in split_positions.values()
        )
        if reciprocal_ok and reciprocal_spans_ok:
            # Canonicalize the pair so the same reciprocal event has one stable
            # orientation in JSONL/VCF, while retaining the remote endpoint.
            local_chrom, remote_chrom = chroms
            local_splits = [sig for sig in signatures if sig.kind == "split" and sig.chrom == local_chrom]
            remote_splits = [sig for sig in signatures if sig.kind == "split" and sig.chrom == remote_chrom]
            remote_mates = [
                sig
                for sig in mate_sigs
                if sig.chrom == remote_chrom and sig.metadata.get("mate_chrom") == local_chrom
            ]
            proposal.svtype_prior = "BND"
            proposal.chrom = local_chrom
            proposal.start = _median_int([sig.start for sig in local_splits])
            proposal.end = proposal.start + 1
            if proposal.end <= proposal.start:
                proposal.end = proposal.start + 1
            proposal.breakpoint_interval = (proposal.start, proposal.end)
            proposal.mate_chrom = remote_chrom
            proposal.mate_pos = _median_int([sig.start for sig in remote_splits])
            remote_orientations = [sig.orientation for sig in remote_mates]
            proposal.mate_orientation = (
                Counter(remote_orientations).most_common(1)[0][0] if remote_orientations else None
            )
            return proposal

    local_span = 0
    remote_span = 0
    if len(split_chroms) == 1 and len(mate_chroms) == 1:
        _local_chrom = next(iter(split_chroms))
        _remote_chrom = next(iter(mate_chroms))
        local_positions = [sig.start for sig in signatures if sig.chrom == _local_chrom]
        remote_positions = [sig.start for sig in signatures if sig.chrom == _remote_chrom]
        local_span = max(local_positions) - min(local_positions)
        remote_span = max(remote_positions) - min(remote_positions)

    clean = (
        len(split_chroms) == 1
        and len(mate_chroms) == 1
        and split_chroms != mate_chroms
        and all(sig.metadata.get("mate_chrom") == next(iter(split_chroms)) for sig in mate_sigs)
        and local_span <= 2 * merge_distance
        and remote_span <= 2 * merge_distance
    )

    if not clean:
        # A two-chrom component whose local/remote breakend clusters span >1Mbp is a
        # repeat hub, not a real BND. Mark it unresolved rather than emitting a bogus
        # BND spanning hundreds of megabases.
        proposal.complex_event = True
        proposal.needs_assembly = True
        proposal.svtype_prior = "UNK"
        _collapse_unresolved_to_local_breakend(proposal, signatures)
        return proposal

    local_chrom = next(iter(split_chroms))
    remote_chrom = next(iter(mate_chroms))
    local_sigs = [sig for sig in signatures if sig.chrom == local_chrom]
    remote_positions = [sig.start for sig in signatures if sig.chrom == remote_chrom]
    remote_orientations = [sig.orientation for sig in mate_sigs if sig.chrom == remote_chrom]

    proposal.svtype_prior = "BND"
    proposal.chrom = local_chrom
    proposal.start = _median_int([sig.start for sig in local_sigs])
    proposal.end = proposal.start + 1
    if proposal.end <= proposal.start:
        proposal.end = proposal.start + 1
    proposal.breakpoint_interval = (proposal.start, proposal.end)
    proposal.mate_chrom = remote_chrom
    proposal.mate_pos = _median_int(remote_positions)
    proposal.mate_orientation = Counter(remote_orientations).most_common(1)[0][0] if remote_orientations else None
    return proposal
