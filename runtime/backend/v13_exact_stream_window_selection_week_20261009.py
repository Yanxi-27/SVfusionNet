"""Bounded exact top128 selection for nearby windows from one BAM stream.

Prepared execution optimization only. Each window keeps its complete original
counts, filtering, tie order and top128. Up to8 windows/16kb span; no model,
labels, cap on input records, output change, or replacement of a running stage.
Real BAM/whole-image parity must pass before a future missing-only worker uses it.
"""
import heapq


def rank(read):
    cigar = read.cigartuples or []
    clip = bool(cigar and (cigar[0][0] == 4 or cigar[-1][0] == 4))
    supplementary = read.has_tag('SA') or read.is_supplementary
    indel = any(op in (1, 2) and size >= 30 for op, size in cigar)
    return read.mapping_quality+30*clip+20*supplementary+50*indel


def exact_windows(bam, chrom, windows, safety=lambda: None):
    """Return (selected_reads, count_receipt) per exact half-open interval.

    BAM iteration order is preserved in every subwindow, including tie ranks.
    Slot/anchor-dependent feature construction must still use the original
    builder separately; sharing top128 never shares a different anchor's image.
    """
    windows = list(dict.fromkeys((int(lo), int(hi)) for lo, hi in windows))
    if not windows or len(windows) > 8:
        raise ValueError('Between1 and8 exact unique windows')
    length = bam.get_reference_length(chrom)
    if any(lo < 0 or hi <= lo or hi > length for lo, hi in windows):
        raise ValueError('Original exact in-reference half-open intervals')
    start, end = min(lo for lo, hi in windows), max(hi for lo, hi in windows)
    if end-start > 16384:
        raise ValueError('Bounded16kb union only; distant windows use independent streams')
    counters = {w: {'all_alignment_records': 0, 'original_builder_eligible': 0,
                    'eligible_query_bases': 0} for w in windows}
    heaps = {w: [] for w in windows}
    streamed = 0
    for read in bam.fetch(chrom, start, end):
        streamed += 1
        if streamed % 500 == 0: safety()
        # HTS bam_endpos uses start+1 for zero reference-consuming span.
        rlo = int(read.reference_start)
        rhi = max(rlo+1, int(read.reference_end or rlo))
        memberships = [w for w in windows if rlo < w[1] and rhi > w[0]]
        eligible = not (read.is_unmapped or read.is_secondary or read.is_duplicate)
        score = rank(read) if eligible and read.mapping_quality >= 5 else None
        for window in memberships:
            counts = counters[window]
            counts['all_alignment_records'] += 1
            if not eligible: continue
            counts['original_builder_eligible'] += 1
            counts['eligible_query_bases'] += read.query_length or 0
            if score is None: continue
            # The negative count is that WINDOW's original ordinal, not the
            # union ordinal, and matches the original heap tie semantics.
            item = (score, -counts['all_alignment_records'], read)
            heap = heaps[window]
            if len(heap) < 128: heapq.heappush(heap, item)
            elif item[:2] > heap[0][:2]: heapq.heapreplace(heap, item)
    safety()
    return {w: ([x[2] for x in sorted(heaps[w], key=lambda x: (-x[0], -x[1]))],
                dict(counters[w], retained_objects=len(heaps[w]),
                     all_records_counted_no_truncation=True,
                     shared_union_alignment_records=streamed)) for w in windows}
