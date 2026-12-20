"""Read-level CIGAR type + coordinate inference.

Bypasses two miscalibrated model heads for DEL/INS candidates:

1. The 2-class presence head outputs presence_SV ~= 0 for ~86% of real
   small DELs, so the `presence_SV < 0.3` gate drops them.
2. The 6-class fine head mislabels ~65% of small DELs as INS.

Both are fixed here by trusting deterministic read-level CIGAR evidence:
D-ops -> DEL, I-ops -> INS, with 1D-clustered median breakpoints.
"""

from __future__ import annotations

import numpy as np
import pysam


def _cluster_1d(values, threshold=50.0):
    """Adjacent values <= threshold -> same cluster."""
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters = [[sorted_vals[0]]]
    for v in sorted_vals[1:]:
        if v - clusters[-1][-1] <= threshold:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return clusters


def _largest_cluster_median(clusters):
    if not clusters:
        return None
    best = max(clusters, key=len)
    return float(np.median(best))


def resolve_type_and_coordinates(aln, chrom, candidate_start, candidate_end):
    """Scan CIGAR in [candidate_start-200, candidate_end+200].

    Returns (cigar_type, start, end):
      - cigar_type is 'DEL', 'INS', or None (no D/I-op evidence).
      - start/end are 1D-clustered median breakpoints of the dominant op
        (fall back to candidate boundaries if clustering yields nothing).
    """
    d_starts = []
    d_ends = []
    i_positions = []
    i_lengths = []

    for read in aln.fetch(chrom, max(0, candidate_start - 200), candidate_end + 200):
        if read.is_unmapped or read.is_secondary or read.is_duplicate:
            continue
        if not read.cigartuples:
            continue
        ref_pos = read.reference_start
        for op, length in read.cigartuples:
            if op == 2 and length >= 50:      # DEL (D-op)
                d_starts.append(float(ref_pos))
                d_ends.append(float(ref_pos + length))
            if op == 1 and length >= 30:      # INS (I-op)
                i_positions.append(float(ref_pos))
                i_lengths.append(float(length))
            if op in (0, 2, 3, 7, 8):         # ops that consume reference
                ref_pos += length

    n_d = len(d_starts)
    n_i = len(i_positions)

    if n_d == 0 and n_i == 0:
        return None, candidate_start, candidate_end

    if n_d >= n_i:
        # DEL dominant
        s_clusters = _cluster_1d(d_starts, threshold=50.0)
        e_clusters = _cluster_1d(d_ends, threshold=50.0)
        s_med = _largest_cluster_median(s_clusters)
        e_med = _largest_cluster_median(e_clusters)
        if s_med is not None and e_med is not None and int(e_med) > int(s_med):
            return "DEL", int(s_med), int(e_med)
        return "DEL", candidate_start, candidate_end

    # INS dominant
    clusters = _cluster_1d(i_positions, threshold=50.0)
    best = max(clusters, key=len)
    pos = float(np.median(best))
    best_set = set(best)
    best_lens = [l for p, l in zip(i_positions, i_lengths) if p in best_set]
    ins_len = float(np.median(best_lens)) if best_lens else 1.0
    return "INS", int(pos), int(pos + max(1, ins_len))