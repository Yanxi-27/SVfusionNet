from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pysam

from .extract_signatures import _is_primary_contig
from .schema import Signature


def _gc_fraction(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    return (seq.count("G") + seq.count("C")) / n


def _gc_strata_expected(bins: list[dict], n_strata: int = 100) -> list[float]:
    strata: dict[int, list[float]] = defaultdict(list)
    for b in bins:
        s = min(n_strata - 1, max(0, int(b["gc"] * n_strata)))
        strata[s].append(b["depth"])
    expected = [0.0] * n_strata
    for s, depths in strata.items():
        expected[s] = float(np.median(depths))
    # nearest-neighbour fill for empty strata
    for s in range(n_strata):
        if expected[s] > 0.0:
            continue
        for d in range(1, n_strata):
            if s - d >= 0 and expected[s - d] > 0.0:
                expected[s] = expected[s - d]
                break
            if s + d < n_strata and expected[s + d] > 0.0:
                expected[s] = expected[s + d]
                break
    return expected


def _stratum(gc: float, n_strata: int) -> int:
    return min(n_strata - 1, max(0, int(gc * n_strata)))


def _chrom_bins(aln, fasta, chrom: str, chrom_len: int, bin_size: int, window_size: int) -> list[dict]:
    bins: list[dict] = []
    for wstart in range(0, chrom_len, window_size):
        wend = min(wstart + window_size, chrom_len)
        cov = aln.count_coverage(chrom, start=wstart, stop=wend, quality_threshold=0)
        depth_arr = np.asarray(cov, dtype=np.float32).sum(axis=0)
        seq = fasta.fetch(chrom, wstart, wend).upper()
        for b in range(wstart, wend, bin_size):
            bend = min(b + bin_size, wend)
            d = float(depth_arr[b - wstart : bend - wstart].mean())
            sub = seq[b - wstart : bend - wstart]
            bins.append({"start": b, "end": bend, "depth": d, "gc": _gc_fraction(sub)})
    return bins


def _segment(
    chrom: str,
    bins: list[dict],
    ratios: list[float],
    raw_median: float,
    ratio_dup: float,
    ratio_del: float,
    min_len: int,
) -> list[Signature]:
    out: list[Signature] = []
    i = 0
    n = len(bins)
    while i < n:
        r = ratios[i]
        if r >= ratio_dup:
            typ = "DUP"
        elif r <= ratio_del:
            typ = "DEL"
        else:
            i += 1
            continue
        j = i
        while j < n:
            rj = ratios[j]
            if typ == "DUP" and rj >= ratio_dup:
                j += 1
            elif typ == "DEL" and rj <= ratio_del:
                j += 1
            else:
                break
        run_start = bins[i]["start"]
        run_end = bins[j - 1]["end"]
        if run_end - run_start >= min_len:
            run_bins = bins[i:j]
            med_ratio = float(np.median(ratios[i:j]))
            mean_raw = float(np.mean([b["depth"] for b in run_bins]))
            # Diagnostic version (no mappability track): extreme-depth bins are only
            # flagged low-confidence, never removed — depth==0 could be a true homozygous
            # DEL and >3x median could be a true tandem DUP.
            low_conf = any(b["depth"] <= 0.0 or b["depth"] > 3.0 * raw_median for b in run_bins)
            out.append(
                Signature(
                    chrom=chrom,
                    start=run_start,
                    end=run_end,
                    kind="depth",
                    svtype_hint=typ,
                    support=1.0,
                    mapq=0.0,
                    orientation=".",
                    depth_mean=mean_raw,
                    depth_shift=float(abs(med_ratio - 1.0)),
                    metadata={
                        "depth_ratio": med_ratio,
                        "low_confidence": low_conf,
                        "n_bins": len(run_bins),
                    },
                )
            )
        i = j
    return out


def extract_normalized_depth(
    bam_path: str,
    fasta_path: str,
    *,
    bin_size: int = 100,
    ratio_dup: float = 1.5,
    ratio_del: float = 0.66,
    min_len: int = 1000,
    primary_contigs_only: bool = True,
    window_size: int = 1_000_000,
    chroms: tuple[str, ...] | None = None,
) -> list[Signature]:
    """GC-corrected normalized depth -> DUP/DEL depth signatures (diagnostic version).

    No mappability track: extreme-depth bins are flagged `low_confidence` in metadata,
    never dropped. This is for the DUP/large-DEL *recall* role; it must NOT be used to
    draw final precision conclusions.
    """
    signatures: list[Signature] = []
    n_strata = 100
    t0 = time.time()
    with pysam.AlignmentFile(bam_path, "rb") as aln, pysam.FastaFile(fasta_path) as fasta:
        targets = [
            (c, L)
            for c, L in zip(aln.references, aln.lengths)
            if not (primary_contigs_only and not _is_primary_contig(c))
            and not (chroms is not None and c not in chroms)
        ]
        for idx, (chrom, chrom_len) in enumerate(targets, 1):
            bins = _chrom_bins(aln, fasta, chrom, chrom_len, bin_size, window_size)
            if bins:
                expected = _gc_strata_expected(bins, n_strata)
                ratios: list[float] = []
                for b in bins:
                    e = expected[_stratum(b["gc"], n_strata)]
                    ratios.append(b["depth"] / e if e > 0.0 else 0.0)
                global_median = float(np.median(ratios))
                if global_median > 0.0:
                    ratios = [r / global_median for r in ratios]
                raw_median = float(np.median([b["depth"] for b in bins])) or 1.0
                signatures.extend(
                    _segment(chrom, bins, ratios, raw_median, ratio_dup, ratio_del, min_len)
                )
            print(
                f"[depth] {idx}/{len(targets)} {chrom} ({chrom_len/1e6:.0f} Mb) "
                f"bins={len(bins)} sigs={len(signatures)} elapsed={time.time() - t0:.0f}s",
                flush=True,
            )
    return signatures
