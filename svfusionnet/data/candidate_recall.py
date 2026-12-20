from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from svfusionnet.stage1 import (
    Proposal,
    SageLiteConfig,
    Stage1Config,
    generate_proposals,
    generate_proposals_sage_lite,
    load_proposals_jsonl,
)


@dataclass
class Candidate:
    chrom: str
    start: int
    end: int
    score: float
    evidence: Dict[str, float] = field(default_factory=dict)
    # ── Fields that must survive Proposal -> Candidate ────────────────────────────
    # These carry the frozen labeling decision and the event structure. Dropping them
    # silently reverted training to the legacy labeling path, which meant `unknown`
    # samples were trained on as if they were real labels. Anything downstream that
    # needs them reads the attribute directly (no getattr default) so a missing field
    # raises instead of quietly falling back.
    proposal_id: str = ""
    svtype_prior: str = "UNK"
    orientation_pattern: str = "."
    mate_chrom: str | None = None
    mate_pos: int | None = None
    mate_orientation: str | None = None
    complex_event: bool = False
    needs_assembly: bool = False
    member_read_ids: list = field(default_factory=list)
    assembly: dict = field(default_factory=dict)
    label: str | None = None
    label_weight: float = 0.0
    label_source: str | None = None
    label_detail: dict = field(default_factory=dict)

    @property
    def center(self) -> int:
        return (self.start + self.end) // 2


@dataclass
class CandidateRecallConfig:
    stage1_engine: str = "legacy"
    proposals_jsonl: str | None = None
    stage1_cache_dir: str | None = None
    force_stage1_rebuild: bool = False
    sage_lite_chunk_size: int = 10_000_000
    sage_lite_csc_max_per_chunk: int = 300
    sage_lite_regions: tuple[str, ...] = ()
    sage_lite_chunk_candidate_cap: int = 0
    # ── Depth stream (must match the training-time candidate pool) ────────────────
    # Training candidates come from stage3_run_depth.py, which runs TWO streams
    # (max_candidates breakpoint + max_depth_candidates depth). If inference omits the
    # depth stream it produces a different, smaller pool — the model would then be scored
    # on a candidate distribution it was never trained on.
    sage_lite_fasta_path: str | None = None
    sage_lite_include_depth: bool = False
    sage_lite_max_depth_candidates: int = 20000
    sage_lite_depth_bin_size: int = 100
    sage_lite_depth_ratio_dup: float = 1.5
    sage_lite_depth_ratio_del: float = 0.66
    sage_lite_depth_min_len: int = 1000
    sage_lite_chunk_unk_cap: int = 0
    sage_lite_chunk_ins_cap: int = 0
    sage_lite_chunk_type_min: int = 0
    window_size: int = 300
    scan_step: int = 100
    min_softclip: int = 3
    min_split: int = 2
    min_indel: int = 2
    min_depth_shift: float = 0.4
    min_score: float = 1.0
    merge_distance: int = 150
    max_candidates: int = 150000
    min_indel_len: int = 30
    min_softclip_len: int = 20
    depth_bin_size: int = 300
    min_support_events: int = 2
    min_support_fraction: float = 0.02
    min_mapq: int = 0
    primary_contigs_only: bool = True
    include_depth_signatures: bool = False
    include_structure_consistency: bool = True
    structure_window_bp: int = 150


def proposal_to_candidate(proposal: Proposal) -> Candidate:
    evidence = dict(proposal.evidence)
    evidence.update(
        {
            "proposal_id": proposal.proposal_id,
            "svtype_prior": proposal.svtype_prior,
            "support_count": float(proposal.support_count),
            "support_fraction": float(proposal.support_fraction),
            "clip_count": float(proposal.clip_count),
            "split_count": float(proposal.split_count),
            "indel_count": float(proposal.indel_count),
            "confidence_score": float(proposal.confidence_score),
            "uncertainty_score": float(proposal.uncertainty_score),
            "orientation_pattern": proposal.orientation_pattern,
            "mate_chrom": proposal.mate_chrom,
            "mate_pos": proposal.mate_pos,
            "mate_orientation": proposal.mate_orientation,
            "complex_event": float(proposal.complex_event),
            "needs_assembly": float(proposal.needs_assembly),
        }
    )
    return Candidate(
        chrom=proposal.chrom,
        start=proposal.start,
        end=proposal.end,
        score=float(proposal.confidence_score * 4.0),
        evidence=evidence,
        proposal_id=proposal.proposal_id,
        svtype_prior=proposal.svtype_prior,
        orientation_pattern=proposal.orientation_pattern,
        mate_chrom=proposal.mate_chrom,
        mate_pos=proposal.mate_pos,
        mate_orientation=proposal.mate_orientation,
        complex_event=bool(proposal.complex_event),
        needs_assembly=bool(proposal.needs_assembly),
        member_read_ids=list(proposal.member_read_ids),
        assembly=dict(proposal.assembly),
        label=getattr(proposal, "label", None),
        label_weight=float(getattr(proposal, "label_weight", 0.0) or 0.0),
        label_source=getattr(proposal, "label_source", None),
        label_detail=dict(getattr(proposal, "label_detail", {}) or {}),
    )


def recall_proposals(bam_path: str, cfg: CandidateRecallConfig, *, save_path: str | None = None) -> List[Proposal]:
    if cfg.proposals_jsonl:
        return load_proposals_jsonl(cfg.proposals_jsonl)

    if cfg.stage1_engine == "sage_lite":
        sage_cfg = SageLiteConfig(
            max_candidates=cfg.max_candidates,
            chunk_size=cfg.sage_lite_chunk_size,
            merge_distance=cfg.merge_distance,
            min_indel_len=cfg.min_indel_len,
            min_softclip_len=cfg.min_softclip_len,
            min_mapq=cfg.min_mapq,
            primary_contigs_only=cfg.primary_contigs_only,
            min_support_events=cfg.min_support_events,
            min_support_fraction=cfg.min_support_fraction,
            min_score=cfg.min_score,
            include_structure_consistency=cfg.include_structure_consistency,
            structure_window_bp=cfg.structure_window_bp,
            csc_max_per_chunk=cfg.sage_lite_csc_max_per_chunk,
            cache_dir=cfg.stage1_cache_dir,
            force_rebuild=cfg.force_stage1_rebuild,
            regions=tuple(cfg.sage_lite_regions),
            chunk_candidate_cap=cfg.sage_lite_chunk_candidate_cap,
            chunk_unk_cap=cfg.sage_lite_chunk_unk_cap,
            chunk_ins_cap=cfg.sage_lite_chunk_ins_cap,
            chunk_type_min=cfg.sage_lite_chunk_type_min,
            fasta_path=cfg.sage_lite_fasta_path,
            include_depth_signatures=cfg.sage_lite_include_depth,
            max_depth_candidates=cfg.sage_lite_max_depth_candidates,
            depth_bin_size=cfg.sage_lite_depth_bin_size,
            depth_ratio_dup=cfg.sage_lite_depth_ratio_dup,
            depth_ratio_del=cfg.sage_lite_depth_ratio_del,
            depth_min_len=cfg.sage_lite_depth_min_len,
        )
        return generate_proposals_sage_lite(bam_path, sage_cfg, save_path=save_path)

    if cfg.stage1_engine != "legacy":
        raise ValueError(f"Unknown stage1 engine: {cfg.stage1_engine}")

    stage1_cfg = Stage1Config(
        max_candidates=cfg.max_candidates,
        min_indel_len=cfg.min_indel_len,
        min_softclip_len=cfg.min_softclip_len,
        min_depth_shift=cfg.min_depth_shift,
        merge_distance=cfg.merge_distance,
        depth_bin_size=cfg.depth_bin_size,
        min_support_events=cfg.min_support_events,
        min_support_fraction=cfg.min_support_fraction,
        min_score=cfg.min_score,
        min_mapq=cfg.min_mapq,
        primary_contigs_only=cfg.primary_contigs_only,
        include_depth_signatures=cfg.include_depth_signatures,
        include_structure_consistency=cfg.include_structure_consistency,
        structure_window_bp=cfg.structure_window_bp,
    )
    return generate_proposals(bam_path, stage1_cfg, save_path=save_path)


def recall_candidates(bam_path: str, cfg: CandidateRecallConfig) -> List[Candidate]:
    return [proposal_to_candidate(p) for p in recall_proposals(bam_path, cfg)]
