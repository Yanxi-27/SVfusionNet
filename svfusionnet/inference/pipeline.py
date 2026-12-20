from __future__ import annotations

from typing import Dict, List

import numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import pysam
import torch

from svfusionnet.constants import (
    IDX_TO_GROUP, IDX_TO_LABEL, IDX_TO_PRESENCE, LABEL_TO_IDX, PRESENCE_TO_IDX,
    BP_BIN_COUNT, LEN_BIN_COUNT, bin_to_bp, bin_to_len,
)
from svfusionnet.data.candidate_recall import Candidate
from svfusionnet.data.dataset import build_coverage_features
from svfusionnet.data.feature_builder import FeatureBuilder
from svfusionnet.data.vcf_utils import SVRecord, decode_prediction_to_record, deduplicate_records
from svfusionnet.inference.local_refinement import refine_from_exact_evidence
from svfusionnet.data.vcf_utils import (
    SVRecord,
    decode_prediction_to_record,
    load_truth_vcf,
    write_vcf,
)
# NOTE: `resolve_type_and_coordinates` (coordinate_inference) is deliberately NOT imported
# any more — CIGAR no longer overrides the model's type or breakpoints.


def _decode_binned_prediction(
    bp_bin_logits: np.ndarray | None,
    len_bin_logits: np.ndarray | None,
    i: int,
    fallback_delta_start: float,
    fallback_delta_end: float,
    fallback_svlen: float,
    bp_residual: np.ndarray | None = None,
    len_residual: np.ndarray | None = None,
) -> tuple[float, float, float, bool, bool]:
    """Decode binned predictions, refined by the within-bin residuals.

    Returns (delta_start, delta_end, svlen, bp_from_bin, len_from_bin).
    Bin-head values are already in bp units; continuous-regression fallback values remain
    in normalised space and must be denormalised downstream.

    The residual head is what turns a 20 bp bin into a ~1 bp call: the bin picks the
    interval, the residual places the endpoint inside it. Length works in log space, so
    `bin_to_len * exp(residual)` is a relative correction.
    """
    bp_from_bin = False
    len_from_bin = False

    if bp_bin_logits is not None:
        bp_bin = bp_bin_logits[i]
        delta_start = bin_to_bp(int(bp_bin[:BP_BIN_COUNT].argmax()))
        delta_end = bin_to_bp(int(bp_bin[BP_BIN_COUNT:].argmax()))
        if bp_residual is not None:
            delta_start += float(bp_residual[i][0])
            delta_end += float(bp_residual[i][1])
        bp_from_bin = True
    else:
        delta_start = fallback_delta_start
        delta_end = fallback_delta_end

    if len_bin_logits is not None:
        svlen_pred = bin_to_len(int(len_bin_logits[i].argmax()))
        if len_residual is not None:
            svlen_pred *= float(np.exp(np.clip(len_residual[i], -0.2, 0.2)))
        len_from_bin = True
    else:
        svlen_pred = fallback_svlen

    return delta_start, delta_end, svlen_pred, bp_from_bin, len_from_bin


def _type_aware_soft_nms(
    records: List[SVRecord],
    *,
    cluster_window: int = 500,
    sigma: float = 0.5,
) -> List[SVRecord]:
    """Type-aware Soft-NMS: penalise overlapping same-type calls, don't delete.

    score ← score × exp(-iou² / sigma)
    Low-scored calls survive for downstream per-type threshold filtering.
    """
    if not records:
        return []

    records = sorted(records, key=lambda r: (r.chrom, r.svtype, r.start, -r.qual))
    n = len(records)

    for i in range(n):
        if records[i].qual <= 0:
            continue
        for j in range(i + 1, n):
            if records[j].qual <= 0:
                continue
            if records[j].chrom != records[i].chrom:
                break
            if records[j].svtype != records[i].svtype:
                continue
            if abs(records[j].start - records[i].start) > cluster_window:
                break

            overlap_start = max(records[i].start, records[j].start)
            overlap_end = min(records[i].end, records[j].end)
            span_i = max(1, records[i].end - records[i].start)
            span_j = max(1, records[j].end - records[j].start)
            iou = max(0.0, (overlap_end - overlap_start) / min(span_i, span_j))
            if iou > 0:
                penalty = np.exp(-(iou ** 2) / sigma)
                records[j].qual = float(records[j].qual) * penalty

    return [r for r in records if r.qual > 0]


def _type_aware_nms(
    records: List[SVRecord],
    *,
    cluster_window: int = 500,
    del_ins_keep: int = 1,
    dup_inv_bnd_keep: int = 1,
    use_soft_nms: bool = True,
) -> List[SVRecord]:
    """Type-aware NMS with optional soft variant."""
    if use_soft_nms:
        return _type_aware_soft_nms(records, cluster_window=cluster_window)

    # Hard NMS fallback
    if not records:
        return []

    records = sorted(records, key=lambda r: (r.chrom, r.svtype, r.start))
    clusters: List[List[SVRecord]] = []

    for rec in records:
        matched = False
        for cluster in clusters:
            ref = cluster[0]
            if (
                rec.chrom == ref.chrom
                and rec.svtype == ref.svtype
                and abs(rec.start - ref.start) <= cluster_window
                and abs(rec.end - ref.end) <= cluster_window
            ):
                cluster.append(rec)
                matched = True
                break
        if not matched:
            clusters.append([rec])

    keep = []
    for cluster in clusters:
        cluster.sort(key=lambda r: r.qual, reverse=True)
        svtype = cluster[0].svtype
        top_k = del_ins_keep if svtype in ("DEL", "INS") else dup_inv_bnd_keep
        keep.extend(cluster[:top_k])

    return keep



# ---------------------------------------------------------------------------
# Exact-semantics parallel FeatureBuilder
#
# IMPORTANT:
# - each worker calls the SAME FeatureBuilder.build()
# - no feature formula is changed
# - ProcessPoolExecutor.map preserves candidate order
# - "spawn" avoids forking an already initialised CUDA process
# ---------------------------------------------------------------------------

_FEATURE_WORKER_ALN = None
_FEATURE_WORKER_FASTA = None
_FEATURE_WORKER_BUILDER = None


def _feature_worker_init(
    bam_path,
    fasta_path,
    feature_cfg,
):
    global _FEATURE_WORKER_ALN
    global _FEATURE_WORKER_FASTA
    global _FEATURE_WORKER_BUILDER

    _FEATURE_WORKER_ALN = pysam.AlignmentFile(
        bam_path,
        "rb",
    )

    _FEATURE_WORKER_FASTA = pysam.FastaFile(
        fasta_path
    )

    _FEATURE_WORKER_BUILDER = FeatureBuilder(
        feature_cfg
    )


def _feature_worker_build(candidate):
    return _FEATURE_WORKER_BUILDER.build(
        _FEATURE_WORKER_ALN,
        _FEATURE_WORKER_FASTA,
        candidate,
    )


@contextmanager
def _candidate_feature_stream(
    *,
    bam_path,
    fasta_path,
    candidates,
    feature_builder,
    feature_workers,
):
    workers = max(
        1,
        int(feature_workers),
    )

    # Canonical sequential path.
    if workers == 1:

        with pysam.AlignmentFile(
            bam_path,
            "rb",
        ) as aln, pysam.FastaFile(
            fasta_path
        ) as fasta:

            yield (
                feature_builder.build(
                    aln,
                    fasta,
                    cand,
                )
                for cand in candidates
            )

        return

    # Parallel path.  map() preserves input order.
    ctx = mp.get_context(
        "spawn"
    )

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_feature_worker_init,
        initargs=(
            bam_path,
            fasta_path,
            feature_builder.cfg,
        ),
    ) as executor:

        yield executor.map(
            _feature_worker_build,
            candidates,
            chunksize=1,
        )


@torch.no_grad()
def infer_candidates(
    model,
    device: torch.device,
    bam_path: str,
    fasta_path: str,
    candidates: List[Candidate],
    feature_builder: FeatureBuilder,
    qual_threshold: float = 5.0,
    max_none_prob: float = 0.5,
    min_presence_sv_prob: float = 0.3,
    batch_size: int = 32,
    feature_workers: int = 1,
    use_model_af: bool = False,
    target_config: Dict | None = None,
    enable_type_nms: bool = True,
    nms_cluster_window: int = 500,
    per_type_presence_thresholds: Dict[str, float] | None = None,
):
    model.eval()
    records = []
    explainability = []

    # V12 final inference uses only image, tokens and coverage/context features.
    # Legacy seq/rule/depth/link/assembly inputs are accepted by the model only for compatibility
    # and are intentionally not constructed here.

    batch_images = []
    batch_tokens = []
    batch_coverage = []
    batch_meta: List[Dict] = []

    def flush_batch():
        nonlocal batch_images, batch_tokens, batch_coverage, batch_meta
        if not batch_images:
            return

        images = torch.from_numpy(np.stack(batch_images, axis=0)).float().to(device)
        tokens = torch.from_numpy(np.stack(batch_tokens, axis=0)).float().to(device)
        coverage = torch.from_numpy(np.stack(batch_coverage, axis=0)).float().to(device)

        outputs = model(
            images,
            tokens,
            coverage_features=coverage,
        )
        probs = torch.softmax(outputs["logits"], dim=-1).cpu().numpy()
        pred_idx = probs.argmax(axis=1)
        pred_prob = probs.max(axis=1)
        fusion_gate = outputs["fusion_gate"].cpu().numpy()
        cross_attn = outputs["cross_attention"].cpu().numpy()

        bp_bin_logits = outputs.get("bp_bin_logits")
        len_bin_logits = outputs.get("len_bin_logits")
        bp_bin_np = bp_bin_logits.cpu().numpy() if bp_bin_logits is not None else None
        len_bin_np = len_bin_logits.cpu().numpy() if len_bin_logits is not None else None
        bp_res_np = outputs["bp_residual"].cpu().numpy() if "bp_residual" in outputs else None
        len_res_np = outputs["len_residual"].cpu().numpy() if "len_residual" in outputs else None

        for i, meta in enumerate(batch_meta):
            none_prob = float(probs[i, LABEL_TO_IDX["NONE"]])
            svtype = IDX_TO_LABEL[int(pred_idx[i])]

            # ── The model is the sole authority. ──────────────────────────────────
            # Type comes from the 6-class head (NONE is class 6) and coordinates from the
            # binned heads. CIGAR is INPUT EVIDENCE only: it never overwrites the predicted
            # type, never overwrites the breakpoints, and a candidate is never dropped just
            # because it lacks a D/I-op read. The previous CIGAR override made the network
            # contribute nothing at all on DEL/INS — i.e. on every Tier1 variant.
            if svtype == "NONE" or none_prob >= max_none_prob:
                continue
            if per_type_presence_thresholds:
                min_pres = per_type_presence_thresholds.get(svtype, min_presence_sv_prob)
            else:
                min_pres = min_presence_sv_prob
            if 1.0 - none_prob < min_pres:
                continue

            # Do not emit a one-ended BND.  The candidate must provide the second
            # breakend and the auxiliary structure head must validate that mate.
            mate_chrom = meta.get("mate_chrom")
            mate_pos = meta.get("mate_pos")
            if svtype == "BND" and (
                mate_chrom is None or mate_pos is None
            ):
                continue
            orientation = meta.get("orientation_pattern", ".")

            delta_start, delta_end, svlen_pred, bp_from_bin, len_from_bin = _decode_binned_prediction(
                bp_bin_np,
                len_bin_np,
                i,
                0.0,
                0.0,
                0.0,
                bp_residual=bp_res_np,
                len_residual=len_res_np,
            )
            rec = decode_prediction_to_record(
                chrom=meta["chrom"],
                candidate_start=meta["candidate_start"],
                candidate_end=meta["candidate_end"],
                predicted_svtype=svtype,
                class_prob=float(pred_prob[i]),
                delta_start=delta_start,
                delta_end=delta_end,
                svlen_pred=svlen_pred,
                bp_from_bin=bp_from_bin,
                len_from_bin=len_from_bin,
                support=float(meta.get("support", 0.0)),
                depth_mean=float(meta.get("depth_mean", 1.0)),
                gt_index=None,
                af_pred=None,
                target_config=target_config,
                orientation=orientation,
                mate_chrom=mate_chrom,
                mate_pos=mate_pos,
                mate_orientation=meta.get("mate_orientation"),
            )
            if rec.qual >= qual_threshold:
                # ------------------------------------------------------------
                # Type-conditioned exact-coordinate refinement.
                #
                # No BAM fetch occurs here.  FeatureBuilder retained exact
                # alignment events from the SAME reads used for the neural
                # inputs.  SVFusionNet remains the sole SVTYPE authority.
                # ------------------------------------------------------------
                refinement = refine_from_exact_evidence(
                    meta.get("exact_evidence", []),
                    candidate_start=meta["candidate_start"],
                    candidate_end=meta["candidate_end"],
                    svtype=svtype,
                    min_support=2,
                    min_mapq=10,
                )

                if refinement.applied:
                    if svtype == "DEL":
                        rec.start = int(refinement.start)
                        rec.end = int(refinement.end)
                        rec.svlen = -max(
                            1,
                            int(
                                refinement.svlen
                            ),
                        )

                    elif svtype == "INS":
                        rec.start = int(refinement.start)

                        # INS is a point event on the reference.
                        rec.end = rec.start + 1

                        rec.svlen = max(
                            1,
                            int(
                                refinement.svlen
                            ),
                        )

                records.append(rec)
                explainability.append(
                    {
                        "chrom": rec.chrom,
                        "start": rec.start,
                        "end": rec.end,
                        "svtype": rec.svtype,
                        "qual": rec.qual,
                        # The explainability dump records what the model actually decided.
                        # presence/group were merged into the 6-class head, so their old
                        # fields are replaced by the type decision and its probability.
                        "type_pred": svtype,
                        "type_prob": float(pred_prob[i]),
                        "none_prob": none_prob,
                        "refinement_applied": bool(refinement.applied),
                        "refinement_source": str(refinement.source),
                        "refinement_support": int(refinement.support),
                        "refinement_position_mad": float(refinement.position_mad),
                        "gt": rec.gt,
                        "af": rec.af,
                        "af_source": "support_depth_proxy",
                        "orientation": orientation,
                        "mate_valid": mate_chrom is not None and mate_pos is not None,
                        "mate_chrom": mate_chrom,
                        "mate_pos": mate_pos,
                        "fusion_gate": fusion_gate[i].tolist(),
                        "cross_attention": cross_attn[i].tolist(),
                    }
                )

        batch_images.clear()
        batch_tokens.clear()
        batch_coverage.clear()
        batch_meta.clear()

    with _candidate_feature_stream(
        bam_path=bam_path,
        fasta_path=fasta_path,
        candidates=candidates,
        feature_builder=feature_builder,
        feature_workers=feature_workers,
    ) as feature_iter:
        for cand, feature_result in zip(
            candidates,
            feature_iter,
        ):
            image, tokens, feat_meta = feature_result
            meta = {
                "chrom": cand.chrom,
                "candidate_start": cand.start,
                "candidate_end": cand.end,
                "support": cand.evidence.get(
                    "support_count",
                    cand.evidence.get("softclip", 0.0)
                    + cand.evidence.get("split", 0.0)
                    + cand.evidence.get("indel", 0.0),
                ),
                "depth_mean": cand.evidence.get("depth_mean", 1.0),
                "mate_chrom": getattr(cand, "mate_chrom", None),
                "mate_pos": getattr(cand, "mate_pos", None),
                "mate_orientation": getattr(cand, "mate_orientation", None),
                "orientation_pattern": cand.orientation_pattern,
                **feat_meta,
            }
            batch_images.append(image)
            batch_tokens.append(tokens)
            batch_coverage.append(
                build_coverage_features(
                    candidate_score=float(cand.score),
                    depth_mean=float(cand.evidence.get("depth_mean", 1.0)),
                    support=float(meta["support"]),
                    depth_shift=float(cand.evidence.get("depth_shift", 0.0)),
                    mapq_mean=float(cand.evidence.get("mapq_mean", 0.0)),
                    strand_imbalance=float(cand.evidence.get("strand_imbalance", 0.0)),
                    proposal_confidence=float(cand.evidence.get("confidence_score", 0.0)),
                    proposal_uncertainty=float(cand.evidence.get("uncertainty_score", 1.0)),
                    support_fraction=float(cand.evidence.get("support_fraction", 0.0)),
                    repeat_flag=float(feat_meta.get("repeat_flag", 0.0)),
                    pattern_consistency_score=float(cand.evidence.get("pattern_consistency_score", 0.0)),
                    complex_read_ratio=float(cand.evidence.get("complex_read_ratio", 0.0)),
                    orientation_flip_support=float(cand.evidence.get("orientation_flip_support", 0.0)),
                    breakpoint_compactness=float(cand.evidence.get("breakpoint_compactness", 0.0)),
                    clip_count=float(cand.evidence.get("clip_count", 0.0)),
                    split_count=float(cand.evidence.get("split_count", 0.0)),
                    indel_count=float(cand.evidence.get("indel_count", 0.0)),
                    orientation_pattern_encoded=float(cand.evidence.get("orientation_pattern_encoded", 0.0)),
                    structure_consistency_score=float(cand.evidence.get("structure_consistency_score", 0.0)),
                    structure_support_reads=float(cand.evidence.get("structure_support_reads", 0.0)),
                )
            )
            batch_meta.append(meta)

            if len(batch_images) >= batch_size:
                flush_batch()

        flush_batch()

    records = deduplicate_records(records)
    if enable_type_nms:
        records = _type_aware_nms(records, cluster_window=nms_cluster_window, use_soft_nms=True)
    return records, explainability
