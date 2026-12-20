from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass
class RefinementResult:
    svtype: str
    start: int
    end: int
    svlen: Optional[int]
    support: int
    applied: bool
    source: str
    position_mad: float


def _median(values):
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _mad(values):
    if not values:
        return float("inf")

    a = np.asarray(values, dtype=np.float64)
    m = np.median(a)

    return float(
        np.median(
            np.abs(a - m)
        )
    )


def _iter_indels(read, min_indel_len=30):

    if read.is_unmapped:
        return

    if read.is_secondary:
        return

    if read.is_duplicate:
        return

    cigar = read.cigartuples or []

    ref_pos = int(read.reference_start)

    for op, length in cigar:

        # M / = / X
        if op in (0, 7, 8):
            ref_pos += length
            continue

        # insertion: consumes query only
        if op == 1:
            if length >= min_indel_len:
                yield {
                    "kind": "INS",
                    "start": ref_pos,
                    "end": ref_pos,
                    "length": int(length),
                    "mapq": int(read.mapping_quality),
                    "read_id": read.query_name,
                }
            continue

        # deletion: consumes reference
        if op == 2:
            if length >= min_indel_len:
                yield {
                    "kind": "DEL",
                    "start": ref_pos,
                    "end": ref_pos + length,
                    "length": int(length),
                    "mapq": int(read.mapping_quality),
                    "read_id": read.query_name,
                }

            ref_pos += length
            continue

        # reference skip
        if op == 3:
            ref_pos += length
            continue

        # soft/hard clip etc. do not consume reference here


def _collect(
    aln,
    chrom,
    candidate_start,
    candidate_end,
    svtype,
    member_read_ids=None,
    flank=500,
    min_mapq=10,
    min_indel_len=30,
    member_only=True,
):

    member_set = set(
        member_read_ids or []
    )

    lo = max(
        0,
        int(candidate_start) - flank,
    )

    hi = max(
        int(candidate_end),
        int(candidate_start),
    ) + flank + 1

    per_read = {}

    for read in aln.fetch(
        chrom,
        lo,
        hi,
    ):

        if read.mapping_quality < min_mapq:
            continue

        if (
            member_only
            and member_set
            and read.query_name not in member_set
        ):
            continue

        best = None
        best_score = None

        for event in _iter_indels(
            read,
            min_indel_len=min_indel_len,
        ):

            if event["kind"] != svtype:
                continue

            if svtype == "DEL":

                score = (
                    abs(
                        event["start"]
                        - candidate_start
                    )
                    +
                    abs(
                        event["end"]
                        - candidate_end
                    )
                )

            else:

                score = abs(
                    event["start"]
                    - candidate_start
                )

            if (
                best_score is None
                or score < best_score
            ):
                best_score = score
                best = event

        if best is not None:
            per_read[
                read.query_name
            ] = best

    return list(
        per_read.values()
    )


def _robust_keep_by_position(
    events,
    svtype,
):

    if len(events) < 3:
        return events

    starts = [
        x["start"]
        for x in events
    ]

    med = _median(starts)
    mad = _mad(starts)

    # Minimum 30 bp tolerance.
    # Expand when supporting reads naturally show more spread.
    threshold = max(
        30.0,
        3.0 * mad,
    )

    kept = [
        x
        for x in events
        if abs(
            x["start"] - med
        ) <= threshold
    ]

    if svtype == "DEL" and len(kept) >= 3:

        ends = [
            x["end"]
            for x in kept
        ]

        emed = _median(ends)
        emad = _mad(ends)

        ethreshold = max(
            30.0,
            3.0 * emad,
        )

        kept2 = [
            x
            for x in kept
            if abs(
                x["end"] - emed
            ) <= ethreshold
        ]

        if len(kept2) >= 2:
            kept = kept2

    return kept


def refine_candidate(
    aln,
    chrom,
    candidate_start,
    candidate_end,
    svtype,
    member_read_ids=None,
    flank=500,
    min_support=2,
    min_mapq=10,
    min_indel_len=30,
):

    svtype = str(
        svtype
    ).upper()

    candidate_start = int(
        candidate_start
    )

    candidate_end = int(
        candidate_end
    )

    if svtype not in {
        "DEL",
        "INS",
    }:

        return RefinementResult(
            svtype=svtype,
            start=candidate_start,
            end=candidate_end,
            svlen=None,
            support=0,
            applied=False,
            source="unsupported_type",
            position_mad=float("inf"),
        )

    # First: use Stage1 supporting read IDs.
    events = _collect(
        aln=aln,
        chrom=chrom,
        candidate_start=candidate_start,
        candidate_end=candidate_end,
        svtype=svtype,
        member_read_ids=member_read_ids,
        flank=flank,
        min_mapq=min_mapq,
        min_indel_len=min_indel_len,
        member_only=True,
    )

    source = "member_reads"

    # Fallback only if Stage1 member reads contain
    # too little exact CIGAR evidence.
    if len(events) < min_support:

        events = _collect(
            aln=aln,
            chrom=chrom,
            candidate_start=candidate_start,
            candidate_end=candidate_end,
            svtype=svtype,
            member_read_ids=None,
            flank=flank,
            min_mapq=min_mapq,
            min_indel_len=min_indel_len,
            member_only=False,
        )

        source = "local_reads"

    events = _robust_keep_by_position(
        events,
        svtype,
    )

    if len(events) < min_support:

        return RefinementResult(
            svtype=svtype,
            start=candidate_start,
            end=candidate_end,
            svlen=None,
            support=len(events),
            applied=False,
            source="insufficient_evidence",
            position_mad=float("inf"),
        )

    starts = [
        x["start"]
        for x in events
    ]

    pos_mad = _mad(
        starts
    )

    # Safety gate:
    # if exact evidence itself is too scattered,
    # do not overwrite the original proposal.
    if pos_mad > 100:

        return RefinementResult(
            svtype=svtype,
            start=candidate_start,
            end=candidate_end,
            svlen=None,
            support=len(events),
            applied=False,
            source="discordant_evidence",
            position_mad=pos_mad,
        )

    refined_start = int(
        round(
            _median(starts)
        )
    )

    if svtype == "DEL":

        ends = [
            x["end"]
            for x in events
        ]

        refined_end = int(
            round(
                _median(ends)
            )
        )

        refined_len = max(
            1,
            refined_end
            - refined_start,
        )

    else:

        lengths = [
            x["length"]
            for x in events
        ]

        refined_end = refined_start

        refined_len = int(
            round(
                _median(lengths)
            )
        )

    return RefinementResult(
        svtype=svtype,
        start=refined_start,
        end=refined_end,
        svlen=refined_len,
        support=len(events),
        applied=True,
        source=source,
        position_mad=pos_mad,
    )


# ======================================================================
# Cache-based refinement
# ======================================================================

def _deduplicate_exact_events(events):
    """Remove events duplicated across the two model breakpoint windows."""
    seen = set()
    out = []

    for x in events:
        key = (
            str(x.get("kind", "")),
            str(x.get("read_id", "")),
            str(x.get("chrom", "")),
            int(x.get("start", 0)),
            int(x.get("end", 0)),
            int(x.get("length", 0)),
        )

        if key in seen:
            continue

        seen.add(key)
        out.append(x)

    return out


def _select_best_event_per_read(
    events,
    *,
    svtype,
    candidate_start,
    candidate_end,
):
    per_read = {}

    for x in events:
        if str(x.get("kind", "")).upper() != svtype:
            continue

        read_id = str(
            x.get(
                "read_id",
                "",
            )
        )

        if svtype == "DEL":
            score = (
                abs(
                    int(x["start"])
                    - int(candidate_start)
                )
                +
                abs(
                    int(x["end"])
                    - int(candidate_end)
                )
            )
        else:
            score = abs(
                int(x["start"])
                - int(candidate_start)
            )

        old = per_read.get(
            read_id
        )

        if (
            old is None
            or score < old[0]
        ):
            per_read[read_id] = (
                score,
                x,
            )

    return [
        v[1]
        for v in per_read.values()
    ]


def refine_from_exact_evidence(
    exact_evidence,
    *,
    candidate_start,
    candidate_end,
    svtype,
    min_support=2,
    min_mapq=10,
):
    """Refine DEL/INS geometry from FeatureBuilder's cached exact events.

    No BAM access occurs in this function.

    SVTYPE remains entirely controlled by SVFusionNet.  If refinement
    evidence is absent or discordant, the candidate/model coordinates
    are retained unchanged.
    """

    svtype = str(
        svtype
    ).upper()

    candidate_start = int(
        candidate_start
    )

    candidate_end = int(
        candidate_end
    )

    # DUP / INV / BND evidence is already cached, but their resolvers
    # are added separately after five-class training is enabled.
    if svtype not in {
        "DEL",
        "INS",
    }:
        return RefinementResult(
            svtype=svtype,
            start=candidate_start,
            end=candidate_end,
            svlen=None,
            support=0,
            applied=False,
            source="cached_not_yet_resolved",
            position_mad=float("inf"),
        )

    events = [
        x
        for x in exact_evidence
        if (
            str(
                x.get(
                    "kind",
                    "",
                )
            ).upper()
            == svtype
            and int(
                x.get(
                    "mapq",
                    0,
                )
            )
            >= min_mapq
        )
    ]

    events = _deduplicate_exact_events(
        events
    )

    # Prefer Stage1 supporting reads whenever they provide enough
    # exact events; otherwise use all local reads from the SAME cache.
    member_events = [
        x
        for x in events
        if bool(
            x.get(
                "is_member",
                False,
            )
        )
    ]

    if len(member_events) >= min_support:
        events = member_events
        source = "cached_member_reads"
    else:
        source = "cached_local_reads"

    events = _select_best_event_per_read(
        events,
        svtype=svtype,
        candidate_start=candidate_start,
        candidate_end=candidate_end,
    )

    events = _robust_keep_by_position(
        events,
        svtype,
    )

    if len(events) < min_support:
        return RefinementResult(
            svtype=svtype,
            start=candidate_start,
            end=candidate_end,
            svlen=None,
            support=len(events),
            applied=False,
            source="cached_insufficient_evidence",
            position_mad=float("inf"),
        )

    starts = [
        int(x["start"])
        for x in events
    ]

    pos_mad = _mad(
        starts
    )

    if pos_mad > 100:
        return RefinementResult(
            svtype=svtype,
            start=candidate_start,
            end=candidate_end,
            svlen=None,
            support=len(events),
            applied=False,
            source="cached_discordant_evidence",
            position_mad=pos_mad,
        )

    refined_start = int(
        round(
            _median(
                starts
            )
        )
    )

    if svtype == "DEL":
        ends = [
            int(x["end"])
            for x in events
        ]

        refined_end = int(
            round(
                _median(
                    ends
                )
            )
        )

        refined_len = max(
            1,
            refined_end
            - refined_start,
        )

    else:
        lengths = [
            int(x["length"])
            for x in events
        ]

        refined_end = refined_start

        refined_len = max(
            1,
            int(
                round(
                    _median(
                        lengths
                    )
                )
            ),
        )

    return RefinementResult(
        svtype=svtype,
        start=refined_start,
        end=refined_end,
        svlen=refined_len,
        support=len(events),
        applied=True,
        source=source,
        position_mad=pos_mad,
    )
