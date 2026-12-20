from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import pysam

# ── Step 7.1: the missing modality ──────────────────────────────────────────
# v7's feature_builder gives clip *length* only. The actual softclip / insertion
# BASES are what separate INS from DEL and carry BND junction identity, so we
# encode them as a breakpoint-anchored sequence pileup.

_BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
SEQ_CHANNELS = 4
SEQ_BREAKPOINTS = 2
SEQ_LEN = 256


def _resolve_contig(references, chrom: str) -> str:
    """Map a candidate contig name onto the BAM/FASTA naming (chr1 <-> 1, chrM <-> MT).

    feature_builder does this; the evidence encoders must too, otherwise a BAM written with
    Ensembl-style names and candidates carrying UCSC-style names raise KeyError inside pysam.
    """
    if chrom in references:
        return chrom
    candidates = [chrom[3:]] if chrom.startswith("chr") else [f"chr{chrom}"]
    if chrom in {"M", "MT", "chrM", "chrMT"}:
        candidates.extend(["MT", "M", "chrM", "chrMT"])
    for cand in candidates:
        if cand in references:
            return cand
    return chrom


@dataclass
class EvidenceConfig:
    window_bp: int = 1024       # fetch window on each side of the breakpoint
    seq_len: int = SEQ_LEN      # encoded sequence length, measured from the junction
    min_clip_len: int = 20
    min_indel_len: int = 30
    min_mapq: int = 5
    max_reads: int = 512
    # Long candidates must not trigger a per-candidate scan of their whole span.
    # Short events retain the original profile; long events use three fixed local
    # windows (left / interior / right) and keep the global trend in 128 bins.
    depth_bin_size: int = 100
    depth_cache_chunk_bp: int = 1_000_000  # kept for config compatibility
    depth_exact_max_span: int = 100_000
    depth_local_window_bp: int = 2_048
    depth_cache_max_windows: int = 4096


def _clip_side_anchor(read, window_lo: int, window_hi: int, min_clip_len: int) -> str | None:
    """'left' / 'right' if this read's softclip anchor sits inside the window."""
    cigar = read.cigartuples
    if not cigar:
        return None
    first_op, first_len = cigar[0]
    if first_op == 4 and first_len >= min_clip_len and window_lo <= read.reference_start <= window_hi:
        return "left"
    last_op, last_len = cigar[-1]
    if (
        last_op == 4
        and last_len >= min_clip_len
        and read.reference_end is not None
        and window_lo <= read.reference_end - 1 <= window_hi
    ):
        return "right"
    return None


def collect_breakpoint_sequences(
    aln: pysam.AlignmentFile,
    chrom: str,
    pos: int,
    cfg: EvidenceConfig,
) -> Dict[str, List[str]]:
    """Gather junction-anchored sequences at one breakpoint.

    Clip sequences are returned 5'->3' **from the junction outward**, so sequences
    from different reads line up at column 0 and can be piled up directly.
    """
    window_lo = max(0, pos - cfg.window_bp)
    window_hi = pos + cfg.window_bp
    clips: List[str] = []
    insertions: List[str] = []

    for read in aln.fetch(chrom, window_lo, window_hi):
        if read.is_unmapped or read.is_secondary or read.is_duplicate:
            continue
        if read.mapping_quality < cfg.min_mapq:
            continue
        seq = read.query_sequence
        if seq is None:
            continue

        side = _clip_side_anchor(read, window_lo, window_hi, cfg.min_clip_len)
        if side == "left":
            # left clip sits at the read's 5' end and the junction is its LAST base,
            # so reverse it to put the junction at column 0 (same as every other read).
            clips.append(seq[: _first_clip_len(read, "left")][::-1])
        elif side == "right":
            # right clip starts at the junction and runs outward -> already anchored.
            clips.append(seq[len(seq) - _first_clip_len(read, "right") :])

        cursor = read.reference_start
        for op, length in read.cigartuples or []:
            if op in (0, 7, 8):
                cursor += length
            elif op == 1:
                if length >= cfg.min_indel_len and window_lo <= cursor <= window_hi:
                    off = _query_offset_at_ref(read, cursor)
                    insertions.append(seq[off : off + length])
            elif op in (2, 3):
                cursor += length

        if len(clips) + len(insertions) >= cfg.max_reads:
            break

    return {"clip": clips, "ins": insertions}


def _first_clip_len(read, side: str) -> int:
    cigar = read.cigartuples or []
    if not cigar:
        return 0
    if side == "left" and cigar[0][0] == 4:
        return cigar[0][1]
    if side == "right" and cigar[-1][0] == 4:
        return cigar[-1][1]
    return 0


def _query_offset_at_ref(read, ref_pos: int) -> int:
    """Query index corresponding to a reference position (insertions included)."""
    cursor = read.reference_start
    q = 0
    for op, length in read.cigartuples or []:
        if op in (0, 7, 8):
            if cursor + length > ref_pos:
                return q + (ref_pos - cursor)
            cursor += length
            q += length
        elif op in (2, 3):
            cursor += length
        elif op == 4:
            q += length
        elif op == 1:
            if cursor == ref_pos:
                return q
            q += length
        elif op == 5:
            continue
    return q


def encode_sequence_pileup(sequences: List[str], seq_len: int) -> np.ndarray:
    """One-hot each sequence from the junction and SUM -> [4, seq_len] count matrix.

    Sequences are junction-anchored, so column 0 is the first base past the
    breakpoint for every read; summing turns the set into a sequence pileup.
    Returns L1-normalised columns so the channel is coverage-robust.
    """
    out = np.zeros((SEQ_CHANNELS, seq_len), dtype=np.float32)
    for seq in sequences:
        chunk = seq[:seq_len].upper()
        for col, base in enumerate(chunk):
            idx = _BASE_IDX.get(base)
            if idx is not None:
                out[idx, col] += 1.0
    col_sums = out.sum(axis=0, keepdims=True)
    return (out / np.maximum(col_sums, 1.0)).astype(np.float32)


def build_evidence(
    aln: pysam.AlignmentFile,
    candidate,
    cfg: EvidenceConfig | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Per-candidate sequence evidence: [2, 4, seq_len] (primary + secondary breakpoint).

    For a two-breakpoint event (DEL/DUP/INV) both windows are filled; single-breakpoint
    events leave the second window zero. A BND fills the primary window from the local
    breakend (mate side is handled by the caller, which has the mate contig loaded).
    """
    cfg = cfg or EvidenceConfig()
    seq_pair = np.zeros((2, SEQ_CHANNELS, cfg.seq_len), dtype=np.float32)
    scalars: Dict[str, float] = {}
    chrom = _resolve_contig(aln.references, candidate.chrom)

    mate_chrom = getattr(candidate, "mate_chrom", None)
    mate_pos = getattr(candidate, "mate_pos", None)
    if mate_chrom is not None and mate_pos is not None:
        # BND has two independent genomic windows. The old path silently encoded
        # only the local end, leaving the mate branch permanently empty.
        breakpoints = [
            (chrom, int(candidate.start)),
            (_resolve_contig(aln.references, str(mate_chrom)), int(mate_pos)),
        ]
    else:
        breakpoints = [(chrom, int(candidate.start))]
        if candidate.end > candidate.start + 1:
            breakpoints.append((chrom, int(candidate.end)))

    for slot, (bp_chrom, pos) in enumerate(breakpoints[:2]):
        collected = collect_breakpoint_sequences(aln, bp_chrom, pos, cfg)
        pooled = collected["clip"] + collected["ins"]
        seq_pair[slot] = encode_sequence_pileup(pooled, cfg.seq_len)
        scalars[f"n_junction_reads_bp{slot}"] = float(len(pooled))
        scalars[f"n_ins_reads_bp{slot}"] = float(len(collected["ins"]))
        scalars[f"max_ins_len_bp{slot}"] = float(max((len(s) for s in collected["ins"]), default=0))
        scalars[f"max_clip_len_bp{slot}"] = float(max((len(s) for s in collected["clip"]), default=0))

    return seq_pair, scalars


# ── Step 7.2: the three remaining evidence channels ─────────────────────────
# Each returns a FIXED-SIZE tensor so it can be stored in the NPZ and fed to the model.
# Every one is zero-tensor-able: an all-zero channel together with its `*_available`
# flag of 0 reproduces the model without that channel, which is how the ablation runs.

RULE_DIM = 7
DEPTH_BINS = 128
LINK_NODES = 16
LINK_FEATURES = 6


class EvidenceCache:
    """Run-local, bounded cache for small depth windows.

    It intentionally never materializes a chromosome-wide coverage vector.  The
    LRU only holds a small number of fixed/short windows and is discarded when
    the caller closes the BAM.  This keeps memory bounded for multi-sample runs.
    """

    def __init__(self, aln: pysam.AlignmentFile, cfg: EvidenceConfig | None = None):
        self.aln = aln
        self.cfg = cfg or EvidenceConfig()
        # A 1 Mb tile is stored as 100 bp means (~40 KB), not as one value per
        # base (~4 MB).  The bounded LRU keeps memory predictable even when a
        # run visits many chromosomes.
        self._depth_tiles: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()

    def _tile_geometry(self) -> tuple[int, int]:
        bin_size = max(1, int(self.cfg.depth_bin_size))
        tile_bp = max(bin_size, int(self.cfg.depth_cache_chunk_bp))
        tile_bp = (tile_bp // bin_size) * bin_size
        return bin_size, tile_bp

    def _read_depth_tile(self, chrom: str, tile_start: int) -> np.ndarray:
        bin_size, tile_bp = self._tile_geometry()
        chrom_len = int(self.aln.get_reference_length(chrom))
        tile_start = max(0, (int(tile_start) // tile_bp) * tile_bp)
        tile_end = min(chrom_len, tile_start + tile_bp)
        if tile_end <= tile_start:
            return np.zeros(0, dtype=np.float32)
        key = (chrom, tile_start)
        cached = self._depth_tiles.get(key)
        if cached is not None:
            self._depth_tiles.move_to_end(key)
            return cached
        cov = self.aln.count_coverage(
            chrom,
            start=tile_start,
            stop=tile_end,
            quality_threshold=0,
        )
        depth = np.asarray(cov, dtype=np.float32).sum(axis=0)
        if depth.size == 0:
            result = np.zeros(0, dtype=np.float32)
        else:
            n_bins = (depth.size + bin_size - 1) // bin_size
            ends = np.minimum(
                np.arange(1, n_bins + 1, dtype=np.int64) * bin_size,
                depth.size,
            )
            starts = np.concatenate(([0], ends[:-1]))
            sums = np.add.reduceat(depth, starts)
            counts = ends - starts
            result = (sums / np.maximum(counts, 1)).astype(np.float32)
        self._depth_tiles[key] = result
        self._depth_tiles.move_to_end(key)
        max_tiles = max(1, int(self.cfg.depth_cache_max_windows))
        while len(self._depth_tiles) > max_tiles:
            self._depth_tiles.popitem(last=False)
        return result

    def _read_depth_window(self, chrom: str, lo: int, hi: int) -> np.ndarray:
        """Return 100bp depth means for a bounded interval from tile cache."""
        chrom_len = int(self.aln.get_reference_length(chrom))
        lo = max(0, int(lo))
        hi = min(chrom_len, int(hi))
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        bin_size, tile_bp = self._tile_geometry()
        first_bin = lo // bin_size
        last_bin = (hi + bin_size - 1) // bin_size
        first_tile = (first_bin * bin_size // tile_bp) * tile_bp
        last_tile = ((max(first_bin, last_bin - 1) * bin_size) // tile_bp) * tile_bp
        pieces = []
        for tile_start in range(first_tile, last_tile + tile_bp, tile_bp):
            tile = self._read_depth_tile(chrom, tile_start)
            tile_first = tile_start // bin_size
            piece_lo = max(first_bin, tile_first)
            piece_hi = min(last_bin, tile_first + len(tile))
            if piece_hi > piece_lo:
                pieces.append(tile[piece_lo - tile_first : piece_hi - tile_first])
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(pieces).astype(np.float32, copy=False)

    def sampled_profile(self, chrom: str, lo: int, hi: int, n: int) -> np.ndarray:
        """Return a profile from one bounded window, preserving old short-event geometry."""
        if hi <= lo or n <= 0:
            return np.zeros(max(0, n), dtype=np.float32)
        depth = self._read_depth_window(chrom, lo, hi)
        if depth.size == 0:
            return np.zeros(n, dtype=np.float32)
        # The returned values are 100 bp means.  Resample them to the fixed
        # profile size; short events remain local and long events never call
        # this method over their complete span.
        edges = np.linspace(0, depth.size, n + 1).astype(int)
        return np.asarray(
            [depth[edges[i] : max(edges[i] + 1, edges[i + 1])].mean() for i in range(n)],
            dtype=np.float32,
        )

    def local_profile(self, chrom: str, center: int, n: int) -> np.ndarray:
        half = max(1, int(self.cfg.depth_local_window_bp))
        return self.sampled_profile(chrom, center - half, center + half, n)


def build_rule_channel(
    aln: pysam.AlignmentFile,
    candidate,
    cfg: EvidenceConfig | None = None,
) -> np.ndarray:
    """The CIGAR rule's own answer, as INPUT EVIDENCE (never as an output override).

    Feed-forward so the network can learn to trust or correct the rule instead of having
    to rediscover it from scratch. Layout:
      [0:3] one-hot rule type (DEL / INS / none), [3] delta_start/500, [4] delta_end/500,
      [5] available flag, [6] log1p(SVLEN). An all-zero vector means "the rule found nothing here".
    """
    cfg = cfg or EvidenceConfig()
    out = np.zeros(RULE_DIM, dtype=np.float32)
    rule_type, r_start, r_end, svlen = _cigar_rule(
        aln,
        _resolve_contig(aln.references, candidate.chrom),
        int(candidate.start),
        int(candidate.end),
        cfg,
    )
    if rule_type is None:
        return out
    out[0 if rule_type == "DEL" else 1] = 1.0
    out[3] = float(np.clip((r_start - int(candidate.start)) / 500.0, -4.0, 4.0))
    out[4] = float(np.clip((r_end - int(candidate.end)) / 500.0, -4.0, 4.0))
    out[5] = 1.0
    out[6] = float(np.log1p(svlen))
    return out


def _cigar_rule(aln, chrom, cand_start, cand_end, cfg):
    """Majority D/I-op vote in fixed windows around the endpoints.

    A candidate's span can be hundreds of megabases.  It is not a valid reason
    to scan every read between its endpoints: the rule channel is breakpoint
    evidence, so it only needs local windows at the available endpoints.
    """
    chrom_len = int(aln.get_reference_length(chrom))
    window = max(1, int(cfg.window_bp))
    intervals = [
        (max(0, int(cand_start) - window), min(chrom_len, int(cand_start) + window)),
        (max(0, int(cand_end) - window), min(chrom_len, int(cand_end) + window)),
    ]
    intervals.sort()
    merged: list[list[int]] = []
    for lo, hi in intervals:
        if hi <= lo:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    deletions = {}
    insertions = {}
    for lo, hi in merged:
        for read in aln.fetch(chrom, lo, hi):
            if read.is_unmapped or read.is_secondary or read.is_duplicate:
                continue
            if read.mapping_quality < cfg.min_mapq:
                continue
            cursor = read.reference_start
            for op, length in read.cigartuples or []:
                if op in (0, 7, 8):
                    cursor += length
                elif op == 1:
                    if length >= cfg.min_indel_len and lo <= cursor <= hi:
                        key = (read.query_name, cursor, length)
                        insertions[key] = (cursor, cursor, length)
                elif op in (2, 3):
                    if op == 2 and length >= cfg.min_indel_len and (
                        lo <= cursor <= hi or lo <= cursor + length <= hi
                    ):
                        key = (read.query_name, cursor, length)
                        deletions[key] = (cursor, cursor + length, length)
                    cursor += length
    if not deletions and not insertions:
        return None, 0, 0, 0
    # Count independent events, not two votes for every deletion endpoint.
    kind, events = ('DEL', deletions) if len(deletions) >= len(insertions) else ('INS', insertions)
    # Restrict the summary to the nearest event per molecule: neighbouring SVs
    # and supplementary copies must not dominate the candidate's evidence.
    per_read = {}
    for (read_id, _, _), event in events.items():
        distance = abs(event[0] - cand_start) + (abs(event[1] - cand_end) if kind == 'DEL' else 0)
        if read_id not in per_read or distance < per_read[read_id][0]:
            per_read[read_id] = (distance, event)
    geometry = np.median([event for _, event in per_read.values()], axis=0)
    return kind, int(geometry[0]), int(geometry[1]), int(geometry[2])



def build_depth_channel(
    aln: pysam.AlignmentFile,
    candidate,
    cfg: EvidenceConfig | None = None,
    cache: EvidenceCache | None = None,
) -> np.ndarray:
    """Normalized depth profile over the candidate region, resampled to DEPTH_BINS.

    Raw coverage divided by the window median (a flat region maps to ~1.0), so a DUP shows
    a block above 1 and a deletion a block below. This is the profile form of the depth
    evidence; the scalar `depth_ratio` alone cannot express where the change starts/ends.
    """
    cfg = cfg or EvidenceConfig()
    out = np.zeros(DEPTH_BINS, dtype=np.float32)
    start = int(candidate.start)
    end = max(start + 1, int(candidate.end))
    span = max(1, end - start)
    chrom = _resolve_contig(aln.references, candidate.chrom)
    chrom_len = aln.get_reference_length(chrom)
    cache = cache or EvidenceCache(aln, cfg)
    if span <= max(1, int(cfg.depth_exact_max_span)):
        # Ordinary events keep the former padded-region geometry.  The depth is
        # read as 100bp means from the bounded tile cache, which is a controlled
        # approximation of the former base-resolution array.
        pad = max(span, 2 * cfg.window_bp)
        lo = max(0, start - pad)
        hi = min(chrom_len, end + pad)
        prof = cache.sampled_profile(chrom, lo, hi, DEPTH_BINS)
    else:
        # A long event is represented by three local observations.  The middle
        # window retains the depth state inside a DEL/DUP, while the endpoint
        # windows retain the flanking state.  The cost is bounded independently
        # of event length and the event remains a full model candidate.
        left_n = DEPTH_BINS // 3
        middle_n = DEPTH_BINS - 2 * left_n
        centers = (start, start + span // 2, end - 1)
        prof = np.concatenate(
            [cache.local_profile(chrom, center, count) for center, count in zip(
                centers, (left_n, middle_n, left_n)
            )]
        )
    if prof.size == 0:
        return out
    med = float(np.median(prof)) or 1.0
    return np.clip(prof / med, 0.0, 5.0).astype(np.float32)


def build_link_channel(
    aln: pysam.AlignmentFile, candidate, cfg: EvidenceConfig | None = None
) -> np.ndarray:
    """Event-level read-link relation set: [LINK_NODES, LINK_FEATURES], support-ordered.

    Nodes are the junction-supporting reads (SA-tagged / supplementary / softclipped) near
    the candidate; per-node features are
      [relative position (signed, /500), is_mate_endpoint, orientation sign,
       support weight, has_SA, is_supplementary].
    Rows are sorted by support then position and zero-padded, so the tensor is a
    deterministic, permutation-ordered encoding of the event's read relation. The model
    pools over nodes with attention, which is permutation-invariant.
    """
    cfg = cfg or EvidenceConfig()
    out = np.zeros((LINK_NODES, LINK_FEATURES), dtype=np.float32)
    lo = max(0, int(candidate.start) - cfg.window_bp)
    hi = int(candidate.end) + cfg.window_bp
    rows = []
    local_chrom = _resolve_contig(aln.references, candidate.chrom)
    sites = [(local_chrom, int(candidate.start), 0.0)]
    mate_chrom = getattr(candidate, "mate_chrom", None)
    mate_pos = getattr(candidate, "mate_pos", None)
    if mate_chrom is not None and mate_pos is not None:
        sites.append((_resolve_contig(aln.references, str(mate_chrom)), int(mate_pos), 1.0))

    seen = set()
    for site_chrom, site_pos, mate_site in sites:
        site_lo = max(0, site_pos - cfg.window_bp)
        site_hi = site_pos + cfg.window_bp
        for read in aln.fetch(site_chrom, site_lo, site_hi):
            if read.is_unmapped or read.is_secondary or read.is_duplicate:
                continue
            if read.mapping_quality < cfg.min_mapq:
                continue
            has_sa = read.has_tag("SA")
            supp = bool(read.is_supplementary)
            cigar = read.cigartuples or []
            clipped = bool(cigar) and (cigar[0][0] == 4 or cigar[-1][0] == 4)
            if not (has_sa or supp or clipped):
                continue
            key = (read.query_name, site_chrom, int(read.reference_start), bool(read.is_supplementary))
            if key in seen:
                continue
            seen.add(key)
            rel = float(np.clip((int(read.reference_start) - site_pos) / 500.0, -4.0, 4.0))
            rows.append(
                [
                    rel,
                    mate_site,
                    -1.0 if read.is_reverse else 1.0,
                    min(1.0, read.mapping_quality / 60.0),
                    1.0 if has_sa else 0.0,
                    1.0 if supp else 0.0,
                ]
            )
    rows.sort(key=lambda r: (-r[3], r[0]))
    for i, row in enumerate(rows[:LINK_NODES]):
        out[i] = row
    return out


def build_assembly_channel(candidate, cfg: EvidenceConfig | None = None) -> np.ndarray:
    """Encode the Step-4 assembly contig(s): [2, 4, seq_len], zeros when absent.

    Same shape as the junction-sequence channel, so the model can reuse one branch for
    both. Without this, `Proposal.assembly` travelled all the way into the candidate and
    then stopped — the assembled contig never influenced a prediction. A candidate with no
    assembly (never triggered, or assembly failed) contributes exact zeros, which the model
    treats as "channel off", so the ablation "assembly vs no assembly" is exact.
    """
    cfg = cfg or EvidenceConfig()
    out = np.zeros((2, SEQ_CHANNELS, cfg.seq_len), dtype=np.float32)
    assembly = getattr(candidate, "assembly", None) or {}
    points = assembly.get("breakpoints") or []
    for slot, bp in enumerate(points[:2]):
        contig = (bp or {}).get("contig")
        if not contig:
            continue
        out[slot] = encode_sequence_pileup([contig], cfg.seq_len)
    return out
