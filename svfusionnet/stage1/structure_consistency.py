from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np

from .schema import Proposal, Signature


def _safe_metadata(sig: Signature) -> dict:
    return getattr(sig, "metadata", None) or {}


def _signal_breakpoints(sig: Signature) -> list[tuple[str, int]]:
    """Return represented breakpoint coordinates for one Stage1 signature."""
    chrom = str(getattr(sig, "chrom", ""))
    start = int(getattr(sig, "start", 0))
    end = int(getattr(sig, "end", start))
    kind = str(getattr(sig, "kind", ""))
    hint = str(getattr(sig, "svtype_hint", ""))

    points: list[tuple[str, int]] = [(chrom, start)]

    # A deletion-like indel represents two genomic breakpoints.
    # INS/softclip/split signatures are treated as local breakpoint evidence.
    if kind == "indel" and hint == "DEL" and end > start:
        points.append((chrom, end))

    return points


def _read_pattern(
    signatures: list[Signature],
) -> tuple[str, list[tuple[str, int]], bool, bool]:
    """Summarise already-extracted Stage1 evidence from one read.

    CSC reuses Stage1 signatures and does not access BAM.
    Complexity is defined by multiple structural events, explicit orientation
    reversal, or split evidence combined with another structural signal.
    """
    if not signatures:
        return "none", [], False, False

    kinds = {str(getattr(sig, "kind", "")) for sig in signatures}
    hints = {str(getattr(sig, "svtype_hint", "")) for sig in signatures}

    has_gap = "indel" in kinds and "DEL" in hints
    has_ins = "indel" in kinds and "INS" in hints
    has_clip = "softclip" in kinds
    has_split = bool(
        kinds & {"split", "split_mate", "supplementary"}
    )

    # Use explicit orientation evidence already extracted by Stage1.
    # Do not infer a flip merely because several signature orientation
    # strings happen to differ.
    has_flip = any(
        str(_safe_metadata(sig).get("connectivity_hint", "")) == "INV"
        or bool(_safe_metadata(sig).get("orientation_flip", False))
        or bool(_safe_metadata(sig).get("has_flip", False))
        for sig in signatures
    )

    breakpoints: list[tuple[str, int]] = []
    for sig in signatures:
        breakpoints.extend(_signal_breakpoints(sig))

    # Approximate the original BAM-based "local_events" in signature space.
    # Softclip itself is not counted as an independent breakpoint event.
    indel_events = sum(
        1
        for sig in signatures
        if str(getattr(sig, "kind", "")) == "indel"
        and str(getattr(sig, "svtype_hint", "")) in {"DEL", "INS"}
    )

    split_event = int(has_split)
    local_events = indel_events + split_event

    complex_read = (
        local_events >= 2
        or has_flip
        or (has_split and (has_gap or has_ins or has_clip))
    )

    # Keep pattern categories semantically distinct.
    if has_split and has_flip:
        label = "split_flip"
    elif local_events >= 2:
        label = "multi_break"
    elif has_split and has_clip:
        label = "clip_split"
    elif has_split:
        label = "split_only"
    elif has_gap:
        label = "gap_like"
    elif has_ins:
        label = "ins_like"
    elif has_clip:
        label = "clip_only"
    else:
        label = "weak"

    return label, breakpoints, complex_read, has_flip

def _breakpoint_compactness(
    proposal: Proposal,
    breakpoints: list[tuple[str, int]],
    window_bp: int,
) -> float:
    """Measure how tightly evidence sits around represented candidate breakpoints.

    Each observed breakpoint is compared with the nearest represented endpoint
    on the same chromosome. This avoids penalising a genuine long DEL/INV just
    because its two correct endpoints are far apart.
    """
    if not breakpoints:
        return 0.0

    targets: list[tuple[str, int]] = [
        (str(proposal.chrom), int(proposal.start)),
    ]

    if int(proposal.end) > int(proposal.start) + 1:
        targets.append((str(proposal.chrom), int(proposal.end)))

    mate_chrom = getattr(proposal, "mate_chrom", None)
    mate_pos = getattr(proposal, "mate_pos", None)

    if mate_chrom is not None and mate_pos is not None:
        targets.append((str(mate_chrom), int(mate_pos)))

    distances: list[float] = []

    for chrom, pos in breakpoints:
        same_chrom = [
            abs(int(pos) - target_pos)
            for target_chrom, target_pos in targets
            if target_chrom == chrom
        ]
        if same_chrom:
            distances.append(float(min(same_chrom)))

    if not distances:
        return 0.0

    # Median is deliberately robust to an occasional noisy/supplementary
    # breakpoint. A perfect endpoint gives 1.0; evidence at >= window_bp gives 0.
    median_distance = float(np.median(np.asarray(distances, dtype=np.float32)))
    norm = float(max(1, int(window_bp)))

    return float(
        max(0.0, min(1.0, 1.0 - median_distance / norm))
    )


def annotate_structure_consistency(
    proposals: list[Proposal],
    signatures_by_proposal: dict[str, list[Signature]],
    *,
    window_bp: int,
    min_indel_len: int = 30,
    min_softclip_len: int = 20,
    min_mapq: int = 0,
) -> list[Proposal]:
    """Annotate CSC directly from the signatures that generated each proposal.

    CSC no longer re-opens or re-scans the BAM. This makes its complexity depend
    on the evidence already extracted by Stage1 instead of candidate span or the
    number of overlapping BAM fetches.

    The four CSC outputs are retained:
      pattern_consistency_score
      complex_read_ratio
      orientation_flip_support
      breakpoint_compactness
    """
    if not proposals:
        return proposals

    for proposal in proposals:
        signatures = signatures_by_proposal.get(
            str(proposal.proposal_id), []
        )

        # Honour the same MAPQ threshold as the Stage1 configuration.
        signatures = [
            sig
            for sig in signatures
            if float(getattr(sig, "mapq", 0.0)) >= float(min_mapq)
        ]

        by_read: dict[str, list[Signature]] = defaultdict(list)
        anonymous: list[Signature] = []

        for sig in signatures:
            read_id = getattr(sig, "read_id", None)
            if read_id is None:
                anonymous.append(sig)
            else:
                by_read[str(read_id)].append(sig)

        # Signatures without a read identifier still contribute independently
        # instead of being silently discarded.
        groups: list[list[Signature]] = list(by_read.values())
        groups.extend([[sig] for sig in anonymous])

        patterns: Counter[str] = Counter()
        breakpoints: list[tuple[str, int]] = []
        complex_reads = 0
        flip_reads = 0
        support_reads = 0

        for read_sigs in groups:
            label, read_bps, is_complex, has_flip = _read_pattern(read_sigs)

            if label == "none":
                continue

            support_reads += 1
            patterns[label] += 1
            breakpoints.extend(read_bps)
            complex_reads += int(is_complex)
            flip_reads += int(has_flip)

        if support_reads <= 0:
            pattern_consistency = 0.0
            complex_read_ratio = 0.0
            orientation_flip_support = 0.0
            breakpoint_compactness = 0.0
            dominant_pattern = "none"
        else:
            dominant_pattern, dominant_count = patterns.most_common(1)[0]

            pattern_consistency = float(
                dominant_count / support_reads
            )
            complex_read_ratio = float(
                complex_reads / support_reads
            )
            orientation_flip_support = float(
                flip_reads / support_reads
            )
            breakpoint_compactness = _breakpoint_compactness(
                proposal,
                breakpoints,
                window_bp,
            )

        structure_consistency = float(
            max(
                0.0,
                min(
                    1.0,
                    0.45 * pattern_consistency
                    + 0.35 * breakpoint_compactness
                    + 0.15 * complex_read_ratio
                    + 0.05 * orientation_flip_support,
                ),
            )
        )

        proposal.evidence.update(
            {
                "pattern_consistency_score": pattern_consistency,
                "complex_read_ratio": complex_read_ratio,
                "orientation_flip_support": orientation_flip_support,
                "breakpoint_compactness": breakpoint_compactness,
                "structure_consistency_score": structure_consistency,
                "structure_support_reads": float(support_reads),
                "dominant_local_pattern": dominant_pattern,
            }
        )

    return proposals
