from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pysam

from svfusionnet.constants import GT_TO_IDX, IDX_TO_GT, LABEL_TO_IDX

from .candidate_recall import Candidate
from .dataset import denormalize_delta_breakpoints, denormalize_svlen_target


@dataclass
class SVRecord:
    chrom: str
    start: int
    end: int
    svtype: str
    svlen: int
    qual: float = 0.0
    support: int = 0
    af: float = 0.0
    gt: str = "0/1"
    id: str = "."
    supervision_source: str = "truth"
    orientation: str = "."
    mate_chrom: str | None = None
    mate_pos: int | None = None
    mate_orientation: str | None = None


def _safe_info_value(value, default=None):
    if value is None:
        return default
    if isinstance(value, tuple):
        return value[0] if value else default
    return value


def _parse_info_fallback(rec) -> dict[str, str]:
    fields = str(rec).rstrip("\n").split("\t")
    if len(fields) < 8:
        return {}
    info_text = fields[7]
    info: dict[str, str] = {}
    for item in info_text.split(";"):
        if not item:
            continue
        if "=" in item:
            key, value = item.split("=", 1)
            info[key] = value
        else:
            info[item] = "1"
    return info


def _infer_sv_from_alleles(rec) -> tuple[str, int] | None:
    if not rec.alts:
        return None

    alt = rec.alts[0]
    if not alt or alt.startswith("<"):
        return None

    ref = rec.ref or ""
    ref_len = len(ref)
    alt_len = len(alt)
    if ref_len == 0 or alt_len == 0 or ref_len == alt_len:
        return None

    svtype = "INS" if alt_len > ref_len else "DEL"
    svlen = alt_len - ref_len
    return svtype, svlen


def _normalize_chrom_name(chrom: str) -> str:
    chrom = str(chrom)
    if chrom.startswith("chr"):
        chrom = chrom[3:]
    if chrom in {"M", "MT"}:
        return "MT"
    return chrom


def _normalize_gt(gt: str) -> str:
    gt = str(gt).replace("|", "/")
    if gt in {"0/0", "0/1", "1/0", "1/1"}:
        return "0/1" if gt == "1/0" else gt
    return "UNK"


def _infer_af_from_gt(gt: str) -> float:
    if gt == "1/1":
        return 1.0
    if gt == "0/1":
        return 0.5
    if gt == "0/0":
        return 0.0
    return 0.0


def _gt_from_index(index: int) -> str:
    return IDX_TO_GT.get(int(index), "UNK")


def load_truth_vcf(vcf_path: str, *, supervision_source: str = "truth") -> Dict[str, List[SVRecord]]:
    records: Dict[str, List[SVRecord]] = {}
    with pysam.VariantFile(vcf_path) as vcf:
        for rec in vcf:
            info_fallback = None
            try:
                svtype = str(_safe_info_value(rec.info.get("SVTYPE"), "NONE"))
                end = int(_safe_info_value(rec.info.get("END"), rec.stop))
                svlen_raw = _safe_info_value(rec.info.get("SVLEN"), end - rec.pos)
                support_raw = _safe_info_value(rec.info.get("SUPPORT"), 0)
                af_raw = _safe_info_value(rec.info.get("AF"), 0.0)
            except ValueError:
                info_fallback = _parse_info_fallback(rec)
                svtype = str(info_fallback.get("SVTYPE", "NONE"))
                if svtype == "NONE" and rec.alts:
                    alt = rec.alts[0]
                    if alt.startswith("<") and alt.endswith(">"):
                        svtype = alt[1:-1]
                end = int(info_fallback.get("END", rec.stop))
                svlen_raw = info_fallback.get("SVLEN", end - rec.pos)
                support_raw = info_fallback.get("SUPPORT", 0)
                af_raw = info_fallback.get("AF", 0.0)

            if svtype == "NONE":
                inferred = _infer_sv_from_alleles(rec)
                if inferred is not None:
                    svtype, svlen_raw = inferred
            try:
                svlen = int(svlen_raw)
            except Exception:
                svlen = int(end - rec.pos)

            support = int(support_raw or 0)
            af = float(af_raw or 0.0)
            gt = "0/1"
            if rec.samples:
                sample = next(iter(rec.samples.values()))
                if "GT" in sample and sample["GT"] is not None:
                    a, b = sample["GT"]
                    gt = f"{a}/{b}"
            gt = _normalize_gt(gt)
            if af == 0.0 and gt != "UNK":
                af = _infer_af_from_gt(gt)

            import re
            bnd_match = re.search(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]", (rec.alts or [""])[0])
            if svtype == "TRA":
                svtype = "BND"
            item = SVRecord(
                chrom=rec.chrom,
                start=max(0, rec.pos - 1),
                end=end,
                svtype=svtype,
                svlen=svlen,
                qual=float(rec.qual or 0.0),
                support=support,
                af=af,
                gt=gt,
                id=rec.id or ".",
                supervision_source=supervision_source,
                mate_chrom=bnd_match.group(1) if bnd_match else None,
                mate_pos=int(bnd_match.group(2)) - 1 if bnd_match else None,
            )
            records.setdefault(_normalize_chrom_name(rec.chrom), []).append(item)

    for chrom in records:
        records[chrom].sort(key=lambda x: x.start)
    return records


def merge_truth_records(*record_sets: Dict[str, List[SVRecord]]) -> Dict[str, List[SVRecord]]:
    """Merge per-chromosome SV records while preserving source annotations."""

    merged: Dict[str, List[SVRecord]] = {}
    for records in record_sets:
        for chrom, items in records.items():
            merged.setdefault(chrom, []).extend(items)

    for chrom in merged:
        merged[chrom].sort(key=lambda x: x.start)
    return merged


def assign_label_and_targets(
    candidate: Candidate,
    truth_records: Dict[str, List[SVRecord]],
    tolerance_bp: int = 200,
    *,
    truvari_style: bool = False,
    truvari_refdist: int = 500,
    truvari_pctsize: float = 0.3,
    forced_record: SVRecord | None = None,
) -> dict:
    """Match candidate to nearest truth variant and return model targets.

    When ``truvari_style=True``, uses Truvari-compatible matching with
    per-SV-type adjustments for SAGE-lite cluster fragmentation:

      - **DEL**: single-endpoint matching (either start OR end within
        refdist).  SAGE-lite splits large DELs into separate left/right
        breakpoint clusters; requiring both endpoints would discard ~95%
        of real SV candidates.  Size-ratio is only checked when both
        endpoints match (body cluster), since single-endpoint candidates
        span only one breakpoint region, not the full SV interval.

      - **INS**: endpoint-distance only; size-ratio is skipped because
        candidate interval width (evidence-spread, ~100–300 bp) is
        unrelated to SVLEN (inserted sequence length, ~50–6000 bp).

      - **DUP / INV**: local-start + size-ratio matching, matching the frozen
        labeler.  Stage1 candidates can carry a breakpoint-local interval whose
        second endpoint is a cluster boundary rather than the truth endpoint;
        requiring both endpoints here would turn a frozen positive into NONE.

      - **BND**: both local and mate breakends must be nearby when available.

    Otherwise falls back to simple nearest-distance matching.

    Returns per-endpoint validity flags (``bp_start_valid``,
    ``bp_end_valid``) and ``both_endpoints_match`` so downstream
    supervision masks can suppress regression loss on out-of-range
    deltas (model breakpoint heads are bounded to ±BP_BIN_HALF_RANGE).
    """
    from svfusionnet.constants import BP_BIN_HALF_RANGE, bp_to_bin, len_to_bin

    if forced_record is not None:
        return targets_from_truth_record(candidate, forced_record, refdist=truvari_refdist)

    chrom_key = _normalize_chrom_name(candidate.chrom)
    records = truth_records.get(chrom_key, [])

    matches = []
    # The frozen matcher uses ``truvari_refdist`` for all geometry checks.
    # The legacy ``tolerance_bp`` must not pre-filter a candidate that is valid
    # under the active Truvari-style contract (for example, a 203 bp INS with
    # the frozen 500 bp reference distance).
    search_tolerance = truvari_refdist if truvari_style else tolerance_bp
    for rec in records:
        if rec.end < candidate.start - search_tolerance:
            continue
        if rec.start > candidate.end + search_tolerance:
            break

        if truvari_style:
            start_dist = abs(rec.start - candidate.start)
            end_dist = abs(rec.end - candidate.end)

            # Type-prior gate (applies to all SV types)
            svtype_prior = str(candidate.evidence.get("svtype_prior", "UNK"))
            if svtype_prior not in ("UNK", "NONE", rec.svtype):
                continue

            if rec.svtype == "DEL":
                # SAGE-lite splits large deletions into separate
                # left-breakpoint / body / right-breakpoint clusters.
                # Each breakpoint cluster captures only one endpoint;
                # requiring both within refdist would kill ~95% of
                # real SV candidates.
                start_ok = start_dist <= truvari_refdist
                end_ok = end_dist <= truvari_refdist
                if not (start_ok or end_ok):
                    continue
                # Size-ratio is only meaningful for the body cluster
                # (both endpoints align).  Single-endpoint candidates
                # span only the evidence neighbourhood (~100-500 bp),
                # not the full SV interval, so comparing their width
                # against truth SVLEN is semantically invalid.
                if start_ok and end_ok:
                    # Keep geometry matching identical to truth_match.py.  For DEL
                    # records, VCF SVLEN can differ by one base from END-POS because
                    # of the anchored VCF representation.  The frozen labeler uses
                    # the half-open truth interval, so the target builder must use it
                    # too; otherwise a frozen positive can become NONE here.
                    truth_interval = max(1, abs(rec.end - rec.start))
                    candidate_interval = max(1, abs(candidate.end - candidate.start))
                    ratio = candidate_interval / float(truth_interval)
                    size_lo = 1.0 - truvari_pctsize
                    size_hi = 1.0 + truvari_pctsize
                    if not (size_lo <= ratio <= size_hi):
                        continue
                # Distance for ranking: use only the matching endpoint
                # so single-endpoint matches sort correctly against
                # body-cluster matches.
                if start_ok and end_ok:
                    dist = start_dist + end_dist
                elif start_ok:
                    dist = start_dist
                else:
                    dist = end_dist

            elif rec.svtype == "INS":
                # Candidate interval width (evidence cluster spread,
                # ~100-300 bp) is unrelated to SVLEN (inserted sequence
                # length, ~50-6000 bp for MEI).  Comparing them via
                # pctsize rejects most true insertions — an Alu (~300 bp
                # SVLEN) with a 250 bp candidate width gives
                # |300-250|/300=0.17≤0.3 (pass), but a LINE-1 (6000 bp)
                # gives |6000-250|/6000=0.96>0.3 (fail) despite the
                # candidate being exactly at the correct insertion site.
                # The candidate interval is an evidence cluster, not the inserted
                # sequence interval.  Only the insertion anchor is comparable to
                # the truth position; requiring the candidate end to be nearby
                # rejects valid positives when the cluster spans >500 bp.
                if start_dist > truvari_refdist:
                    continue
                dist = start_dist

            elif rec.svtype == "BND":
                # BND is a point event (breakend, SVLEN≈0); size-ratio is
                # meaningless because truth_svlen=max(1, 0)=1 makes any
                # candidate >1bp fail.  Match on breakpoint proximity only.
                if start_dist > truvari_refdist or end_dist > truvari_refdist:
                    continue
                dist = start_dist + end_dist

            else:
                # DUP / INV: keep geometry identical to truth_match.py.  The
                # frozen labeler matches the local breakpoint plus interval
                # size; a Stage1 interval end may be a cluster boundary and
                # is not required to equal the truth endpoint.
                if start_dist > truvari_refdist:
                    continue
                truth_interval = max(1, abs(rec.end - rec.start))
                candidate_interval = max(1, abs(candidate.end - candidate.start))
                ratio = candidate_interval / float(truth_interval)
                size_lo = 1.0 - truvari_pctsize
                size_hi = 1.0 + truvari_pctsize
                if not (size_lo <= ratio <= size_hi):
                    continue
                dist = start_dist
        else:
            dist = abs(rec.start - candidate.start) + abs(rec.end - candidate.end)

        matches.append((dist, rec))

    if not matches:
        return {
            "label": LABEL_TO_IDX["NONE"],
            "delta_breakpoints": [0.0, 0.0],
            "svlen": 0.0,
            "gt_label": "UNK",
            "af_label": 0.0,
            "supervision_source": "none",
            "matched_svtype": "NONE",
            "matched_id": ".",
            "matched": None,
            "bp_bin_start": bp_to_bin(0.0),
            "bp_bin_end": bp_to_bin(0.0),
            "len_bin": len_to_bin(0.0),
            "is_truvari_match": False,
            "bp_start_valid": False,
            "bp_end_valid": False,
            "both_endpoints_match": False,
        }

    _, best = min(matches, key=lambda x: x[0])
    delta_start = float(best.start - candidate.start)
    delta_end = float(best.end - candidate.end)

    # Per-endpoint validity: is the delta within the model's ±BP_BIN_HALF_RANGE
    # regression range?  Out-of-range deltas get masked in the loss so the model
    # doesn't learn spurious long-range regressions.
    bp_start_valid = abs(delta_start) <= BP_BIN_HALF_RANGE
    bp_end_valid = abs(delta_end) <= BP_BIN_HALF_RANGE

    # Did BOTH endpoints pass the Truvari refdist check?
    # Used downstream to decide svlen supervision (single-endpoint
    # candidates see only one breakpoint — svlen is still learnable
    # from depth / discordant-pair signals, but we record this for
    # diagnostic transparency).
    start_dist = abs(best.start - candidate.start)
    end_dist = abs(best.end - candidate.end)
    both_ok = (start_dist <= truvari_refdist) and (end_dist <= truvari_refdist)

    return {
        "label": LABEL_TO_IDX.get(best.svtype, LABEL_TO_IDX["NONE"]),
        "delta_breakpoints": [delta_start, delta_end],
        "svlen": float(best.svlen),
        "gt_label": best.gt,
        "af_label": float(best.af),
        "supervision_source": best.supervision_source,
        "matched_svtype": best.svtype,
        "matched_id": best.id,
        "matched": best,
        "bp_bin_start": bp_to_bin(delta_start),
        "bp_bin_end": bp_to_bin(delta_end),
        "len_bin": len_to_bin(float(best.svlen)),
        "is_truvari_match": True,
        "bp_start_valid": bp_start_valid,
        "bp_end_valid": bp_end_valid,
        "both_endpoints_match": both_ok,
    }


def targets_from_truth_record(
    candidate: Candidate,
    record: SVRecord,
    *,
    refdist: int = 500,
    allow_type_override: bool = False,
) -> dict:
    """Build geometry/auxiliary targets from an already validated truth match.

    Frozen Step-6 labeling and model-target construction are separate contracts. The
    labeler decides whether a candidate is positive using type+position; this helper
    then derives the truth offsets and length target without reapplying a candidate
    size filter. A stale label/truth pair still fails the explicit coordinate/type checks.
    """
    from svfusionnet.constants import BP_BIN_HALF_RANGE, bp_to_bin, len_to_bin

    if _normalize_chrom_name(candidate.chrom) != _normalize_chrom_name(record.chrom):
        raise ValueError(f"frozen truth chromosome mismatch: {candidate.chrom} vs {record.chrom}")
    candidate_type = str(candidate.evidence.get("svtype_prior", "UNK")).upper()

    # Stage1 SVTYPE is an evidence prior, not the final biological label.
    # By default frozen positives remain strict.  Only the explicitly marked
    # simulation truth-first path may let truth override an incorrect Stage1
    # prior (e.g. Stage1 INS/UNK evidence that belongs to a truth DUP).
    if (
        not allow_type_override
        and candidate_type not in {"UNK", str(record.svtype).upper()}
    ):
        raise ValueError(
            f"frozen truth type mismatch: {candidate_type} vs {record.svtype}"
        )
    # Frozen positives may be complete intervals or local breakend
    # fragments.  For ordinary interval SVs, either endpoint may provide
    # valid local supervision; the other endpoint is independently masked
    # downstream.  BND remains anchored by its local start breakend.
    start_ok = abs(int(candidate.start) - int(record.start)) <= refdist
    end_ok = abs(int(candidate.end) - int(record.end)) <= refdist

    if str(record.svtype).upper() == "BND":
        if not start_ok:
            raise ValueError(
                f"frozen BND local-breakend mismatch: "
                f"candidate={candidate.start} truth={record.start} "
                f"refdist={refdist}"
            )
    elif not (start_ok or end_ok):
        raise ValueError(
            f"frozen truth endpoint mismatch: "
            f"candidate={candidate.start}-{candidate.end} "
            f"truth={record.start}-{record.end} "
            f"refdist={refdist}"
        )

    if record.svtype == "BND":
        cm = getattr(candidate, "mate_chrom", None)
        cp = getattr(candidate, "mate_pos", None)
        if record.mate_chrom is not None and record.mate_pos is not None:
            if cm is None or cp is None:
                raise ValueError("frozen BND positive has no candidate mate")
            if _normalize_chrom_name(cm) != _normalize_chrom_name(record.mate_chrom):
                raise ValueError("frozen BND mate chromosome mismatch")
            if abs(int(cp) - int(record.mate_pos)) > refdist:
                raise ValueError("frozen BND mate position mismatch")

    delta_start = float(record.start - candidate.start)
    delta_end = float(record.end - candidate.end)
    start_valid = abs(delta_start) <= BP_BIN_HALF_RANGE
    end_valid = abs(delta_end) <= BP_BIN_HALF_RANGE
    both_ok = abs(record.start - candidate.start) <= refdist and abs(record.end - candidate.end) <= refdist
    return {
        "label": LABEL_TO_IDX.get(record.svtype, LABEL_TO_IDX["NONE"]),
        "delta_breakpoints": [delta_start, delta_end],
        "svlen": float(record.svlen),
        "gt_label": record.gt,
        "af_label": float(record.af),
        "supervision_source": record.supervision_source,
        "matched_svtype": record.svtype,
        "matched_id": record.id,
        "matched": record,
        "bp_bin_start": bp_to_bin(delta_start),
        "bp_bin_end": bp_to_bin(delta_end),
        "len_bin": len_to_bin(float(record.svlen)),
        # This is a position-only frozen label, not a final Truvari evaluation match.
        "is_truvari_match": False,
        "is_position_match": True,
        "bp_start_valid": start_valid,
        "bp_end_valid": end_valid,
        "both_endpoints_match": both_ok,
    }


def _qual_from_prob(prob: float) -> float:
    p = min(max(prob, 1e-6), 1 - 1e-6)
    return float(-10.0 * np.log10(1.0 - p))


def write_vcf(
    records: Iterable[SVRecord],
    out_vcf: str,
    reference_fasta: Optional[str] = None,
    sample_name: str = "SAMPLE",
) -> None:
    header = ["##fileformat=VCFv4.2", "##source=SVFusionNet"]
    if reference_fasta:
        with pysam.FastaFile(reference_fasta) as fa:
            for chrom, length in zip(fa.references, fa.lengths):
                header.append(f"##contig=<ID={chrom},length={length}>")

    header.extend(
        [
            '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="SV type">',
            '##INFO=<ID=END,Number=1,Type=Integer,Description="End position">',
            '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="SV length">',
            '##INFO=<ID=SUPPORT,Number=1,Type=Integer,Description="Supporting reads">',
            '##INFO=<ID=AF,Number=1,Type=Float,Description="Allele fraction">',
            '##INFO=<ID=MATEID,Number=1,Type=String,Description="Paired breakend ID">',
            '##INFO=<ID=MATECHROM,Number=1,Type=String,Description="Paired breakend contig">',
            '##INFO=<ID=MATEPOS,Number=1,Type=Integer,Description="Paired breakend position">',
            '##INFO=<ID=STRANDS,Number=1,Type=String,Description="Local and mate orientations">',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_name}",
        ]
    )

    with open(out_vcf, "w", encoding="utf-8") as f:
        for line in header:
            f.write(line + "\n")

        next_id = 1

        def _bnd_alt(local_fwd: bool, mate_chrom: str, mate_pos: int, mate_fwd: bool) -> str:
            locus = f"{mate_chrom}:{mate_pos + 1}"
            if local_fwd and mate_fwd:
                return f"N]{locus}]"
            if local_fwd and not mate_fwd:
                return f"N[{locus}["
            if not local_fwd and mate_fwd:
                return f"]{locus}]N"
            return f"[{locus}[N"

        for rec in records:
            if rec.svtype == "BND" and rec.mate_chrom is not None and rec.mate_pos is not None:
                # A single EventCandidate represents both ends. Emit a reciprocal pair so
                # downstream VCF/Truvari consumers do not see a one-ended pseudo-BND.
                base_id = rec.id if rec.id not in {"", "."} else f"svfusionnet_{next_id}"
                next_id += 1
                mate_id = f"{base_id}_mate"
                local_fwd = str(rec.orientation).upper() != "REV"
                mate_fwd = str(rec.mate_orientation or "FWD").upper() != "REV"
                local_info = (
                    f"SVTYPE=BND;END={rec.start + 1};SVLEN=0;SUPPORT={rec.support};"
                    f"AF={rec.af:.4f};MATEID={mate_id};MATECHROM={rec.mate_chrom};"
                    f"MATEPOS={rec.mate_pos + 1};STRANDS={rec.orientation},{rec.mate_orientation or '.'}"
                )
                mate_info = (
                    f"SVTYPE=BND;END={rec.mate_pos + 1};SVLEN=0;SUPPORT={rec.support};"
                    f"AF={rec.af:.4f};MATEID={base_id};MATECHROM={rec.chrom};"
                    f"MATEPOS={rec.start + 1};STRANDS={rec.mate_orientation or '.'},{rec.orientation}"
                )
                rows = [
                    [rec.chrom, str(rec.start + 1), base_id, "N",
                     _bnd_alt(local_fwd, rec.mate_chrom, rec.mate_pos, mate_fwd),
                     f"{rec.qual:.2f}", "PASS", local_info, "GT", rec.gt],
                    [rec.mate_chrom, str(rec.mate_pos + 1), mate_id, "N",
                     _bnd_alt(mate_fwd, rec.chrom, rec.start, local_fwd),
                     f"{rec.qual:.2f}", "PASS", mate_info, "GT", rec.gt],
                ]
                for row in rows:
                    f.write("\t".join(row) + "\n")
                continue

            record_id = rec.id
            if record_id in {"", "."}:
                record_id = f"svfusionnet_{next_id}"
                next_id += 1
            alt = f"<{rec.svtype}>"
            info = f"SVTYPE={rec.svtype};END={rec.end};SVLEN={rec.svlen};SUPPORT={rec.support};AF={rec.af:.4f}"
            row = [
                rec.chrom,
                str(rec.start + 1),
                record_id,
                "N",
                alt,
                f"{rec.qual:.2f}",
                "PASS",
                info,
                "GT",
                rec.gt,
            ]
            f.write("\t".join(row) + "\n")


def decode_prediction_to_record(
    chrom: str,
    candidate_start: int,
    candidate_end: int,
    predicted_svtype: str,
    class_prob: float,
    delta_start: float,
    delta_end: float,
    svlen_pred: float,
    support: float,
    depth_mean: float,
    gt_index: int | None = None,
    af_pred: float | None = None,
    target_config: dict | None = None,
    bp_from_bin: bool = False,
    len_from_bin: bool = False,
    orientation: str = ".",
    mate_chrom: str | None = None,
    mate_pos: int | None = None,
    mate_orientation: str | None = None,
) -> SVRecord:
    """Convert model outputs to an SVRecord with genomic coordinates.

    Bin-head predictions (bp_from_bin / len_from_bin) are already in raw bp
    and skip denormalisation.  Continuous-regression outputs go through the
    normal denorm path (``denormalize_delta_breakpoints`` ×scale,
    ``denormalize_svlen_target`` expm1 for log1p).
    """
    if bp_from_bin:
        refined_start = max(0, int(round(candidate_start + delta_start)))
        if predicted_svtype in {"INS", "BND"}:
            # INS is a POINT event on the reference: VCF 4.2 puts the span at zero and
            # carries the size in SVLEN. Emitting END = POS + window made strict Truvari
            # treat the record as a span-carrying replacement. SVLEN is unaffected — it
            # comes from the length head below, not from end - start.
            refined_end = refined_start + 1
        else:
            refined_end = max(refined_start + 1, int(round(candidate_end + delta_end)))
    else:
        denorm_bp = denormalize_delta_breakpoints([delta_start, delta_end], target_config=target_config)
        refined_start = max(0, int(round(candidate_start + float(denorm_bp[0]))))
        refined_end = max(refined_start + 1, int(round(candidate_end + float(denorm_bp[1]))))

    if len_from_bin:
        predicted_length = int(round(abs(svlen_pred)))
    else:
        predicted_length = int(
            round(abs(denormalize_svlen_target(svlen_pred, target_config=target_config)))
        )

    # The breakpoint heads define the reference interval for span SVs.  Keeping an
    # independently predicted length in SVLEN while END comes from the endpoint head
    # produces internally contradictory VCF records (and makes Truvari evaluate a
    # different event from the one written in END).  The length head remains trained
    # and is authoritative for point INS events; for DEL/DUP/INV the endpoint span is
    # the canonical length.  BND has no scalar length.
    if predicted_svtype == "BND":
        svlen = 0
    elif predicted_svtype == "INS":
        svlen = max(1, predicted_length)
    else:
        span = max(1, abs(refined_end - refined_start))
        svlen = -span if predicted_svtype == "DEL" else span

    af = float(min(1.0, max(0.0, af_pred if af_pred is not None else support / max(1.0, depth_mean))))
    if gt_index is not None and gt_index != GT_TO_IDX["UNK"]:
        gt = _gt_from_index(gt_index)
    else:
        gt = "./."  # Detection model does not estimate genotype.

    return SVRecord(
        chrom=chrom,
        start=refined_start,
        end=refined_end,
        svtype=predicted_svtype,
        svlen=svlen,
        qual=_qual_from_prob(class_prob),
        support=int(round(support)),
        af=af,
        gt=gt,
        orientation=str(orientation),
        mate_chrom=mate_chrom if predicted_svtype == "BND" else None,
        mate_pos=int(mate_pos) if predicted_svtype == "BND" and mate_pos is not None else None,
        mate_orientation=mate_orientation if predicted_svtype == "BND" else None,
    )


def deduplicate_records(records: List[SVRecord], distance: int = 100) -> List[SVRecord]:
    if not records:
        return []
    records = sorted(records, key=lambda r: (r.chrom, r.start, -r.qual))
    keep: List[SVRecord] = []

    for rec in records:
        if not keep:
            keep.append(rec)
            continue

        last = keep[-1]
        same_group = (
            rec.chrom == last.chrom
            and rec.svtype == last.svtype
            and abs(rec.start - last.start) <= distance
            and abs(rec.end - last.end) <= distance
        )
        if same_group:
            if rec.qual > last.qual:
                keep[-1] = rec
        else:
            keep.append(rec)
    return keep
