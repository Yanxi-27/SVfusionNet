from __future__ import annotations

from collections import defaultdict
from .schema import Signature


TYPE_CLUSTER_DISTANCE = {
    "INS": 80,
    "DEL": 120,
    "DUP": 250,
    "INV": 250,
    "BND": 60,
    "UNK": 100,
}


def _compatible_type(a: str, b: str) -> bool:
    return a == b or "UNK" in {a, b}


def cluster_signatures(signatures: list[Signature], merge_distance: int) -> list[list[Signature]]:
    by_chrom: dict[str, list[Signature]] = defaultdict(list)

    for sig in signatures:
        by_chrom[sig.chrom].append(sig)

    clusters: list[list[Signature]] = []

    for _, items in by_chrom.items():
        items.sort(key=lambda x: (x.center, x.start, x.end))

        current: list[Signature] = []
        current_type = "UNK"
        current_end = -1

        for sig in items:
            sig_type = sig.svtype_hint or "UNK"

            # Bound the whole cluster, not just each successive gap. Otherwise
            # a dense chain can already span a chromosome before graph union.
            gap = sig.center - current[0].center if current else 0

            allowed = (
                TYPE_CLUSTER_DISTANCE.get(current_type, merge_distance)
                if current
                else merge_distance
            )

            allowed = max(
                allowed,
                TYPE_CLUSTER_DISTANCE.get(sig_type, merge_distance),
                merge_distance,
            )

            if current and (
                not _compatible_type(current_type, sig_type)
                or gap > allowed
            ):
                clusters.append(current)
                current = []
                current_type = "UNK"

            if not current:
                current = [sig]
                current_type = sig_type
                current_end = sig.center
                continue

            current.append(sig)

            if current_type == "UNK":
                current_type = sig_type

            current_end = max(current_end, sig.center)

        if current:
            clusters.append(current)

    return clusters
