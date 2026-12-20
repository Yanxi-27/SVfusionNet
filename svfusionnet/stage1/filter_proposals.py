from __future__ import annotations

from .schema import Proposal


def filter_proposals(
    proposals: list[Proposal],
    *,
    min_support_events: int,
    min_support_fraction: float,
    min_score: float,
) -> list[Proposal]:
    kept: list[Proposal] = []
    for proposal in proposals:
        adaptive_support = max(min_support_events, int(round(proposal.evidence.get("depth_mean", 0.0) * min_support_fraction)))
        depth_evidence = 1 if proposal.depth_shift >= 0.3 else 0
        evidence_total = proposal.clip_count + proposal.split_count + proposal.indel_count + depth_evidence
        structure_rescue = (
            proposal.evidence.get("structure_consistency_score", 0.0) >= 0.7
            and proposal.evidence.get("structure_support_reads", 0.0) >= 1.0
        )
        if evidence_total < adaptive_support and proposal.confidence_score * 4.0 < min_score and not structure_rescue:
            continue
        kept.append(proposal)
    return kept
