from __future__ import annotations

import math

from .schema import Proposal


def score_proposal(proposal: Proposal) -> tuple[float, float]:
    source_diversity = len(set(proposal.evidence_sources))
    support_score = math.tanh(proposal.support_count / 8.0)
    fraction_score = math.tanh(proposal.support_fraction * 6.0)
    depth_score = math.tanh(max(0.0, proposal.depth_shift))
    mapq_score = min(1.0, proposal.mapq_mean / 60.0)
    diversity_score = min(1.0, source_diversity / 4.0)
    structure_score = float(proposal.evidence.get("structure_consistency_score", 0.0))
    structure_support = math.tanh(float(proposal.evidence.get("structure_support_reads", 0.0)) / 4.0)
    structure_score = min(1.0, max(0.0, 0.75 * structure_score + 0.25 * structure_support))

    confidence = (
        0.31 * support_score
        + 0.18 * fraction_score
        + 0.18 * depth_score
        + 0.14 * mapq_score
        + 0.09 * diversity_score
        + 0.10 * structure_score
    )
    confidence = float(min(1.0, max(0.0, confidence)))
    uncertainty = float(min(1.0, max(0.0, 1.0 - confidence * (0.65 + 0.25 * diversity_score + 0.1 * structure_score))))
    return confidence, uncertainty
