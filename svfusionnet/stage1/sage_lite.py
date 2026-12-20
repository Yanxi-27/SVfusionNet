from __future__ import annotations

import time
from dataclasses import dataclass

import pysam

from .cluster_signatures import cluster_signatures
from .depth import extract_normalized_depth
from .event_graph import build_read_link_edges, dedup_signatures, union_find_components
from .extract_signatures import _clip_signatures, _indel_signatures, _is_primary_contig, _split_signatures
from .filter_proposals import filter_proposals
from .fuse_proposals import fuse_event_region
from .proposal_io import save_proposals_jsonl
from .schema import Proposal, Signature
from .score_proposals import score_proposal
from .structure_consistency import annotate_structure_consistency


@dataclass
class SageLiteConfig:
    max_candidates: int = 150000
    chunk_size: int = 10_000_000
    merge_distance: int = 150
    min_indel_len: int = 30
    min_softclip_len: int = 20
    min_mapq: int = 0
    primary_contigs_only: bool = True
    min_support_events: int = 2
    min_support_fraction: float = 0.02
    min_score: float = 1.0
    include_structure_consistency: bool = True
    structure_window_bp: int = 150
    csc_max_global: int = 50000
    csc_max_per_chunk: int = 300
    csc_high_confidence: float = 0.35
    csc_borderline_score: float = 0.18
    cache_dir: str | None = None
    force_rebuild: bool = False
    progress_interval_reads: int = 250000
    regions: tuple[str, ...] = ()
    # Deprecated chunk-level caps (Step 2): accepted for backward compatibility
    # but ignored — only the final global max_candidates cap applies.
    chunk_candidate_cap: int = 0
    chunk_unk_cap: int = 0
    chunk_ins_cap: int = 0
    chunk_type_min: int = 0
    # Step 3: normalized depth (GC-corrected, diagnostic version without mappability)
    fasta_path: str | None = None
    include_depth_signatures: bool = False
    depth_bin_size: int = 100
    depth_ratio_dup: float = 1.5
    depth_ratio_del: float = 0.66
    depth_min_len: int = 1000
    max_depth_candidates: int = 20000


def _iter_primary_chunks(aln: pysam.AlignmentFile, cfg: SageLiteConfig):
    for chrom, chrom_len in zip(aln.references, aln.lengths):
        if cfg.primary_contigs_only and not _is_primary_contig(chrom):
            continue
        for start in range(0, chrom_len, cfg.chunk_size):
            end = min(start + cfg.chunk_size, chrom_len)
            yield chrom, start, end


def _parse_region(region: str, aln: pysam.AlignmentFile) -> tuple[str, int, int]:
    if ":" not in region:
        chrom = region
        if chrom not in aln.references:
            raise ValueError(f"Region contig is not in BAM header: {region}")
        return chrom, 0, int(aln.get_reference_length(chrom))

    chrom, span = region.split(":", 1)
    if chrom not in aln.references:
        raise ValueError(f"Region contig is not in BAM header: {region}")
    if "-" not in span:
        raise ValueError(f"Region must use chrom:start-end format, got: {region}")
    start_text, end_text = span.split("-", 1)
    start = max(0, int(start_text.replace(",", "")))
    end = min(int(aln.get_reference_length(chrom)), int(end_text.replace(",", "")))
    if end <= start:
        raise ValueError(f"Region end must be greater than start, got: {region}")
    return chrom, start, end


def _iter_configured_chunks(aln: pysam.AlignmentFile, cfg: SageLiteConfig):
    if not cfg.regions:
        yield from _iter_primary_chunks(aln, cfg)
        return

    for region in cfg.regions:
        chrom, region_start, region_end = _parse_region(region, aln)
        if cfg.primary_contigs_only and not _is_primary_contig(chrom):
            continue
        for start in range(region_start, region_end, cfg.chunk_size):
            end = min(start + cfg.chunk_size, region_end)
            yield chrom, start, end


def _signature_in_chunk(sig: Signature, chrom: str, start: int, end: int) -> bool:
    return sig.chrom == chrom and start <= sig.center < end


def _extract_chunk_signatures(
    aln: pysam.AlignmentFile,
    *,
    chrom: str,
    start: int,
    end: int,
    cfg: SageLiteConfig,
) -> tuple[list[Signature], int]:
    signatures: list[Signature] = []
    scanned_reads = 0
    t0 = time.time()

    for read in aln.fetch(chrom, start, end):
        if read.is_unmapped or read.is_secondary or read.is_duplicate:
            continue
        if read.mapping_quality < cfg.min_mapq:
            continue

        scanned_reads += 1
        read_signatures: list[Signature] = []
        read_signatures.extend(_split_signatures(read))
        read_signatures.extend(_clip_signatures(read, min_softclip_len=cfg.min_softclip_len))
        read_signatures.extend(_indel_signatures(read, min_indel_len=cfg.min_indel_len))

        # link signatures (split / split_mate) are kept globally (no chunk filter) so that
        # cross-chrom and cross-chunk read-links survive; local signatures stay in-chunk.
        for sig in read_signatures:
            if sig.kind in {"split", "split_mate"}:
                signatures.append(sig)
            elif _signature_in_chunk(sig, chrom, start, end):
                signatures.append(sig)

        if cfg.progress_interval_reads > 0 and scanned_reads % cfg.progress_interval_reads == 0:
            elapsed = time.time() - t0
            print(
                f"[SAGE-lite] {chrom}:{start}-{end} "
                f"scanned_reads={scanned_reads} signatures={len(signatures)} elapsed={elapsed:.1f}s",
                flush=True,
            )

    return signatures, scanned_reads


def _score_proposals(proposals: list[Proposal]) -> list[Proposal]:
    for proposal in proposals:
        confidence, uncertainty = score_proposal(proposal)
        proposal.confidence_score = confidence
        proposal.uncertainty_score = uncertainty
        proposal.evidence["confidence_score"] = confidence
        proposal.evidence["uncertainty_score"] = uncertainty
    return proposals


def _needs_csc(proposal: Proposal, cfg: SageLiteConfig) -> bool:
    if proposal.svtype_prior in {"INV", "BND"}:
        return True
    if proposal.split_count > 0:
        return True
    if proposal.confidence_score >= cfg.csc_high_confidence:
        return True
    score = proposal.confidence_score * 4.0
    if cfg.csc_borderline_score <= score <= cfg.min_score:
        return True
    if proposal.support_count <= 2 and (proposal.indel_count > 0 or proposal.clip_count > 0) and proposal.mapq_mean >= 40:
        return True
    return False


def _select_csc_candidates(proposals: list[Proposal], cfg: SageLiteConfig) -> list[Proposal]:
    candidates = [proposal for proposal in proposals if _needs_csc(proposal, cfg)]
    candidates.sort(
        key=lambda p: (
            p.svtype_prior in {"INV", "BND"},
            p.split_count,
            p.support_count,
            p.confidence_score,
            p.mapq_mean,
        ),
        reverse=True,
    )
    cap = cfg.csc_max_global if cfg.csc_max_global > 0 else cfg.csc_max_per_chunk
    if cap > 0:
        return candidates[:cap]
    return candidates


def _deduplicate_proposals(proposals: list[Proposal], merge_distance: int) -> list[Proposal]:
    proposals = sorted(
        proposals,
        key=lambda p: (p.confidence_score, p.support_count, p.split_count + p.indel_count + p.clip_count),
        reverse=True,
    )
    kept: list[Proposal] = []
    bin_size = max(1, merge_distance)
    by_bin: dict[tuple[str, str, int], list[Proposal]] = {}
    for proposal in proposals:
        duplicate = False
        bin_idx = proposal.start // bin_size
        for nearby_bin in (bin_idx - 1, bin_idx, bin_idx + 1):
            candidates = by_bin.get((proposal.chrom, proposal.svtype_prior, nearby_bin), [])
            if any(
                abs(proposal.start - other.start) <= merge_distance
                and abs(proposal.end - other.end) <= merge_distance
                and proposal.mate_chrom == other.mate_chrom
                and proposal.mate_orientation == other.mate_orientation
                and (
                    proposal.mate_pos is None and other.mate_pos is None
                    or proposal.mate_pos is not None and other.mate_pos is not None
                    and abs(proposal.mate_pos - other.mate_pos) <= merge_distance
                )
                for other in candidates
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(proposal)
            by_bin.setdefault((proposal.chrom, proposal.svtype_prior, bin_idx), []).append(proposal)
    kept.sort(key=lambda p: (p.confidence_score, p.support_count, p.depth_shift), reverse=True)
    return kept


def _renumber_proposals(proposals: list[Proposal]) -> list[Proposal]:
    for idx, proposal in enumerate(proposals):
        proposal.proposal_id = f"sage_lite_{idx:07d}"
    return proposals


def _extract_all_signatures(
    bam_path: str,
    cfg: SageLiteConfig,
) -> list[Signature]:
    all_signatures: list[Signature] = []
    total_reads = 0
    t0 = time.time()

    with pysam.AlignmentFile(bam_path, "rb") as aln:
        chunks = list(_iter_configured_chunks(aln, cfg))
        print(f"[SAGE-lite] chunks={len(chunks)}", flush=True)
        for chunk_idx, (chrom, start, end) in enumerate(chunks, 1):
            signatures, scanned_reads = _extract_chunk_signatures(
                aln, chrom=chrom, start=start, end=end, cfg=cfg
            )
            total_reads += scanned_reads
            all_signatures.extend(signatures)
            if chunk_idx % 10 == 0 or chunk_idx == len(chunks):
                elapsed = time.time() - t0
                print(
                    f"[SAGE-lite] extracted {chunk_idx}/{len(chunks)} {chrom}:{start}-{end} "
                    f"signatures={len(all_signatures)} reads={total_reads} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    deduped = dedup_signatures(all_signatures)
    print(
        f"[SAGE-lite] raw_signatures={len(all_signatures)} deduped={len(deduped)} "
        f"removed={len(all_signatures) - len(deduped)}",
        flush=True,
    )
    return deduped


def generate_proposals_sage_lite(
    bam_path: str,
    cfg: SageLiteConfig,
    *,
    save_path: str | None = None,
) -> list[Proposal]:
    t0 = time.time()
    signatures = _extract_all_signatures(bam_path, cfg)

    depth_sigs: list[Signature] = []
    if cfg.include_depth_signatures and cfg.fasta_path:
        depth_sigs = extract_normalized_depth(
            bam_path,
            cfg.fasta_path,
            bin_size=cfg.depth_bin_size,
            ratio_dup=cfg.depth_ratio_dup,
            ratio_del=cfg.depth_ratio_del,
            min_len=cfg.depth_min_len,
            primary_contigs_only=cfg.primary_contigs_only,
            chroms=tuple(cfg.regions) if cfg.regions else None,
        )

    # Path A: breakpoint events (read-link only) — identical to Step 2, preserves
    # DEL/INS recall. Depth signatures are NOT merged into these.
    bp_sigs = [s for s in signatures if s.kind != "depth"]
    clusters = cluster_signatures(bp_sigs, merge_distance=cfg.merge_distance)
    read_edges = build_read_link_edges(clusters, cfg.merge_distance)
    components = union_find_components(len(clusters), read_edges, max_component_clusters=2)
    linked = sum(1 for comp in components if len(comp) > 1)

    bp_events: list[Proposal] = []

    # Keep only component membership here, not duplicate Signature objects.
    # CSC can reconstruct the already-extracted evidence for selected proposals
    # without performing any additional BAM access.
    event_components: dict[str, tuple[int, ...]] = {}

    for comp_idx, comp in enumerate(components):
        proposal_id = f"event_{comp_idx:07d}"
        union_sigs = [
            sig
            for cluster_idx in comp
            for sig in clusters[cluster_idx]
        ]

        proposal = fuse_event_region(
            union_sigs,
            proposal_id=proposal_id,
            merge_distance=cfg.merge_distance,
        )

        bp_events.append(proposal)
        event_components[proposal_id] = tuple(comp)

    bp_events = _score_proposals(bp_events)

    if cfg.include_structure_consistency and bp_events:
        csc_targets = _select_csc_candidates(bp_events, cfg)

        csc_signatures: dict[str, list[Signature]] = {}

        for proposal in csc_targets:
            comp = event_components.get(
                str(proposal.proposal_id), ()
            )

            csc_signatures[str(proposal.proposal_id)] = [
                sig
                for cluster_idx in comp
                for sig in clusters[cluster_idx]
            ]

        annotate_structure_consistency(
            csc_targets,
            csc_signatures,
            window_bp=cfg.structure_window_bp,
            min_indel_len=cfg.min_indel_len,
            min_softclip_len=cfg.min_softclip_len,
            min_mapq=cfg.min_mapq,
        )

        bp_events = _score_proposals(bp_events)
    bp_events = filter_proposals(
        bp_events,
        min_support_events=cfg.min_support_events,
        min_support_fraction=cfg.min_support_fraction,
        min_score=cfg.min_score,
    )
    bp_events = _deduplicate_proposals(bp_events, cfg.merge_distance)
    bp_events.sort(key=lambda p: (p.confidence_score, p.support_count, p.depth_shift), reverse=True)
    bp_events = bp_events[: cfg.max_candidates]

    # Path B: depth events (DUP / large DEL), standalone, separate budget so they never
    # displace the read-backed DEL/INS candidates that Tier1 truth actually contains.
    depth_events: list[Proposal] = []
    if depth_sigs:
        depth_clusters = cluster_signatures(depth_sigs, merge_distance=cfg.merge_distance)
        depth_events = [
            fuse_event_region(cluster, proposal_id=f"depth_{idx:07d}", merge_distance=cfg.merge_distance)
            for idx, cluster in enumerate(depth_clusters)
        ]
        depth_events = _score_proposals(depth_events)
        depth_events = filter_proposals(
            depth_events,
            min_support_events=cfg.min_support_events,
            min_support_fraction=cfg.min_support_fraction,
            min_score=cfg.min_score,
        )
        depth_events = _deduplicate_proposals(depth_events, cfg.merge_distance)
        depth_events.sort(key=lambda p: (p.confidence_score, p.depth_shift, p.support_count), reverse=True)
        depth_events = depth_events[: cfg.max_depth_candidates]

    events = bp_events + depth_events
    events = _renumber_proposals(events)

    print(
        f"[SAGE-lite] clusters={len(clusters)} read_link_edges={len(read_edges)} "
        f"linked_components={linked} bp_events={len(bp_events)} "
        f"depth_events={len(depth_events)}",
        flush=True,
    )

    # Depth-only events (DUP with no split/softclip/indel breakpoints) legitimately have
    # no member_read_ids; the stale-schema check only applies to alignment-backed events.
    alignment_events = [p for p in events if p.clip_count + p.split_count + p.indel_count > 0]
    n_member = sum(1 for p in alignment_events if p.member_read_ids)
    ratio = n_member / max(1, len(alignment_events))
    if alignment_events and ratio < 0.8:
        raise RuntimeError(
            f"[SAGE-lite] schema self-check failed: only {ratio:.2%} alignment events have member_read_ids. "
            f"Stale/pre-Step2 proposals detected; regenerate with a fresh output dir."
        )

    if save_path:
        save_proposals_jsonl(events, save_path)
    elapsed = time.time() - t0
    print(
        f"[SAGE-lite] final={len(events)} bp={len(bp_events)} depth={len(depth_events)} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return events
