from __future__ import annotations

from dataclasses import dataclass

from .cluster_signatures import cluster_signatures
from .extract_signatures import extract_signatures
from .filter_proposals import filter_proposals
from .fuse_proposals import fuse_clusters_to_proposals
from .proposal_io import save_proposals_jsonl
from .schema import Proposal
from .score_proposals import score_proposal
from .structure_consistency import annotate_structure_consistency


@dataclass
class Stage1Config:
    max_candidates: int = 100000
    min_indel_len: int = 30
    min_softclip_len: int = 20
    min_depth_shift: float = 0.4
    merge_distance: int = 150
    depth_bin_size: int = 300
    min_support_events: int = 2
    min_support_fraction: float = 0.02
    min_score: float = 1.0
    min_mapq: int = 0
    primary_contigs_only: bool = True
    include_depth_signatures: bool = False
    include_structure_consistency: bool = True
    structure_window_bp: int = 150


def generate_proposals(
    bam_path: str,
    cfg: Stage1Config,
    *,
    save_path: str | None = None,
) -> list[Proposal]:
    signatures = extract_signatures(
        bam_path,
        min_indel_len=cfg.min_indel_len,
        min_softclip_len=cfg.min_softclip_len,
        min_depth_shift=cfg.min_depth_shift,
        depth_bin_size=cfg.depth_bin_size,
        min_mapq=cfg.min_mapq,
        primary_contigs_only=cfg.primary_contigs_only,
        include_depth_signatures=cfg.include_depth_signatures,
    )
    clusters = cluster_signatures(signatures, merge_distance=cfg.merge_distance)
    proposals = fuse_clusters_to_proposals(clusters)
    if cfg.include_structure_consistency:
        proposals = annotate_structure_consistency(
            proposals,
            bam_path,
            window_bp=cfg.structure_window_bp,
            min_indel_len=cfg.min_indel_len,
            min_softclip_len=cfg.min_softclip_len,
            min_mapq=cfg.min_mapq,
        )

    rescored: list[Proposal] = []
    for proposal in proposals:
        confidence, uncertainty = score_proposal(proposal)
        proposal.confidence_score = confidence
        proposal.uncertainty_score = uncertainty
        proposal.evidence["confidence_score"] = confidence
        proposal.evidence["uncertainty_score"] = uncertainty
        rescored.append(proposal)

    filtered = filter_proposals(
        rescored,
        min_support_events=cfg.min_support_events,
        min_support_fraction=cfg.min_support_fraction,
        min_score=cfg.min_score,
    )
    filtered.sort(key=lambda x: (x.confidence_score, x.support_count, x.depth_shift), reverse=True)
    filtered = filtered[: cfg.max_candidates]

    if save_path:
        save_proposals_jsonl(filtered, save_path)
    return filtered
