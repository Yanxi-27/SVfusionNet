#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svfusionnet.constants import IDX_TO_LABEL, LABEL_TO_IDX
from svfusionnet.data.candidate_recall import Candidate, CandidateRecallConfig, proposal_to_candidate, recall_proposals
from svfusionnet.data.dataset import build_coverage_features
from svfusionnet.data.feature_builder import FeatureBuilder, FeatureConfig
from svfusionnet.data.evidence_encoder import (
    EvidenceConfig,
    EvidenceCache,
    build_assembly_channel,
    build_depth_channel,
    build_evidence,
    build_link_channel,
    build_rule_channel,
)
from svfusionnet.data.vcf_utils import (
    SVRecord,
    assign_label_and_targets,
    load_truth_vcf,
    merge_truth_records,
    targets_from_truth_record,
)
from svfusionnet.constants import LABEL_TO_IDX
from svfusionnet.utils.io import ensure_dir


def _resolve_contig_for_prepare(aln, chrom: str) -> str:
    """Resolve the candidate contig name without opening or changing any file."""
    if chrom in aln.references:
        return chrom
    aliases = [chrom[3:]] if chrom.startswith("chr") else [f"chr{chrom}"]
    if chrom in {"M", "MT", "chrM", "chrMT"}:
        aliases.extend(["MT", "M", "chrM", "chrMT"])
    for alias in aliases:
        if alias in aln.references:
            return alias
    raise KeyError(f"Unable to resolve chromosome name '{chrom}'")


def _compute_supervision_masks(
    label: int,
    gt_label: str,
    af_label: float,
    truth_strength: str,
    none_label: int,
    svtype_prior: str,
    supervision_source: str = "truth",
    background_weight: float = 0.2,
    extended_background_weight: float = 0.1,
    gt_aux_weight: float = 0.2,
    pseudo_objectness_weight: float = 0.5,
    pseudo_type_weight: float = 0.5,
    pseudo_breakpoint_weight: float = 0.3,
    pseudo_svlen_weight: float = 0.3,
    bnd_objectness_weight: float = 0.35,
    bnd_type_weight: float = 0.25,
    bnd_breakpoint_weight: float = 0.2,
    simulation_weight_scale: float = 0.5,
    enable_extended_background: bool = False,
    frozen_label: str | None = None,
    # ── Per-endpoint validity (from assign_label_and_targets) ─────────
    bp_start_valid: bool = True,
    bp_end_valid: bool = True,
    both_endpoints_match: bool = True,
) -> dict[str, float]:
    """Compute per-task supervision masks.

    New in v7-fix: ``bp_start_valid`` / ``bp_end_valid`` / ``both_endpoints_match``
    are propagated from ``assign_label_and_targets`` and allow the loss to
    independently gate the left- and right-breakpoint regression heads.
    When a DEL candidate matches only one endpoint (SAGE-lite cluster
    fragmentation), the far-endpoint delta may exceed the model's ±500 bp
    prediction range — that endpoint's mask is set to zero while the near
    endpoint retains full supervision.
    """
    is_matched_positive = label != none_label
    is_matched_delins = label in {LABEL_TO_IDX["DEL"], LABEL_TO_IDX["INS"]}
    is_matched_dupinv = label in {LABEL_TO_IDX["DUP"], LABEL_TO_IDX["INV"]}
    is_matched_bnd = label == LABEL_TO_IDX["BND"]
    is_unmatched_delins_like_bg = (not is_matched_positive) and svtype_prior in {"DEL", "INS"}
    is_unmatched_dupinvbnd_like_bg = (not is_matched_positive) and svtype_prior in {"DUP", "INV", "BND"}
    is_unmatched_unknown = (not is_matched_positive) and svtype_prior not in {"DEL", "INS", "DUP", "INV", "BND"}
    is_pseudo = supervision_source == "pseudo" or truth_strength == "pseudo"
    is_simulation = supervision_source == "simulation" or truth_strength == "simulation"
    is_truth = supervision_source == "truth" and not (is_pseudo or is_simulation)

    source_scale = simulation_weight_scale if is_simulation else 1.0

    # Frozen Step-6 labels are authoritative. A high-confidence negative is a
    # supervised NONE example; an unknown is completely unsupervised. The legacy
    # branches below remain available for old, unlabeled manifests.
    if frozen_label == "unknown":
        fine_mask = 0.0
        presence_mask = 0.0
        group_mask = 0.0
        bp_mask = 0.0
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0
    elif frozen_label == "negative":
        fine_mask = 1.0
        presence_mask = 0.0
        group_mask = 0.0
        bp_mask = 0.0
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0
    elif frozen_label == "positive" and is_matched_positive:
        # Truth-complete simulation positives are full-strength positives. The
        # outer label_weight still applies to every loss term.
        fine_mask = 1.0
        presence_mask = 1.0
        group_mask = 1.0 if is_matched_delins else 0.0
        bp_mask = 1.0
        svlen_mask = 0.0 if is_matched_bnd else 1.0
        gt_mask = gt_aux_weight if gt_label != "UNK" and not is_simulation else 0.0
        af_mask = 0.0
    elif is_truth and is_matched_delins:
        fine_mask = 1.0
        presence_mask = 1.0
        group_mask = 1.0
        bp_mask = 1.0
        svlen_mask = 1.0
        gt_mask = gt_aux_weight if gt_label != "UNK" else 0.0
        af_mask = 0.0
    elif (is_pseudo or is_simulation) and (is_matched_delins or is_matched_dupinv):
        fine_mask = pseudo_type_weight * source_scale
        presence_mask = pseudo_objectness_weight * source_scale
        group_mask = 0.0
        bp_mask = pseudo_breakpoint_weight * source_scale
        svlen_mask = pseudo_svlen_weight * source_scale
        gt_mask = 0.0
        af_mask = 0.0
    elif (is_pseudo or is_simulation) and is_matched_bnd:
        fine_mask = bnd_type_weight * source_scale
        presence_mask = bnd_objectness_weight * source_scale
        group_mask = 0.0
        bp_mask = bnd_breakpoint_weight * source_scale
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0
    elif is_unmatched_delins_like_bg:
        fine_mask = 0.0
        presence_mask = background_weight
        group_mask = 0.0
        bp_mask = 0.0
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0
    elif is_unmatched_dupinvbnd_like_bg and enable_extended_background:
        fine_mask = 0.0
        presence_mask = extended_background_weight
        group_mask = 0.0
        bp_mask = 0.0
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0
    elif is_unmatched_unknown:
        fine_mask = 0.0
        presence_mask = background_weight * 0.5
        group_mask = 0.0
        bp_mask = 0.0
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0
    else:
        fine_mask = 0.0
        presence_mask = 0.0
        group_mask = 0.0
        bp_mask = 0.0
        svlen_mask = 0.0
        gt_mask = 0.0
        af_mask = 0.0

    # DUP/INV may be represented by a local breakend fragment.
    # Such a candidate is still useful for type classification and for any
    # individually valid local breakpoint, but it does not contain enough
    # structural information to supervise the full event length.
    if is_matched_dupinv and not both_endpoints_match:
        svlen_mask = 0.0

    # BND has no conventional interval SVLEN and its remote endpoint is
    # represented explicitly by mate_chrom/mate_pos, not candidate_end.
    if is_matched_bnd:
        svlen_mask = 0.0
        bp_end_valid = False

    return {
        "fine_mask": fine_mask,
        "presence_mask": presence_mask,
        "group_mask": group_mask,
        "type_mask": fine_mask,
        "bbox_mask": bp_mask,
        "bp_mask": bp_mask,
        # ── Per-endpoint masks (v7-fix) ──────────────────────────────
        # When a DEL candidate matches only one endpoint, the far-endpoint
        # delta can exceed BP_BIN_HALF_RANGE (±500 bp).  These independent
        # masks allow the loss to suppress regression on out-of-range
        # endpoints while retaining full supervision on the near endpoint.
        "bp_start_mask": bp_mask if bp_start_valid else 0.0,
        "bp_end_mask": bp_mask if bp_end_valid else 0.0,
        "svlen_mask": svlen_mask,
        "gt_mask": gt_mask,
        "af_mask": af_mask,
    }


def _flatten_records(records_by_chrom: dict[str, list[SVRecord]]) -> list[SVRecord]:
    records: list[SVRecord] = []
    for items in records_by_chrom.values():
        records.extend(items)
    records.sort(key=lambda rec: (rec.chrom, rec.start, rec.end, rec.svtype, rec.id))
    return records


def _find_frozen_truth_record(detail: dict, truth_by_chrom: dict[str, list[SVRecord]]) -> SVRecord | None:
    """Resolve the exact record used by label_candidates for frozen geometry targets."""
    wanted_id = str(detail.get("truth_id") or "")
    wanted_chrom = str(detail.get("truth_chrom") or "")
    if wanted_chrom.startswith("chr"):
        wanted_chrom = wanted_chrom[3:]
    if wanted_chrom in {"M", "MT"}:
        wanted_chrom = "MT"
    wanted_pos = detail.get("truth_pos")
    wanted_type = str(detail.get("truth_type") or "").upper()
    try:
        wanted_pos = int(wanted_pos) if wanted_pos is not None else None
    except (TypeError, ValueError):
        wanted_pos = None

    # Prefer the stable VCF ID.  The fallback position is needed for VCF records that
    # have no ID; label_candidates uses the same fallback when it builds truth_id.
    for rec in truth_by_chrom.get(wanted_chrom, []):
        if wanted_type and str(rec.svtype).upper() != wanted_type:
            continue
        if wanted_id and wanted_id != "." and str(rec.id) == wanted_id:
            return rec
    if wanted_pos is not None:
        for rec in truth_by_chrom.get(wanted_chrom, []):
            if wanted_type and str(rec.svtype).upper() != wanted_type:
                continue
            if int(rec.start) == wanted_pos:
                return rec
    return None


def _record_to_injected_candidate(record: SVRecord, *, source: str, index: int) -> Candidate:
    start = max(0, int(record.start))
    end = max(start + 1, int(record.end))
    svtype = str(record.svtype)
    support = float(max(1, record.support))
    score = 2.5 if source == "pseudo" else 1.5
    split_like = svtype in {"DUP", "INV", "BND"}

    return Candidate(
        chrom=record.chrom,
        start=start,
        end=end,
        score=score,
        evidence={
            "proposal_id": f"{source}_injected_{index:07d}",
            "svtype_prior": svtype,
            "candidate_source": f"{source}_injected",
            "confidence_score": score / 4.0,
            "uncertainty_score": 1.0 - min(1.0, score / 4.0),
            "support_count": support,
            "support_fraction": support,
            "clip_count": 0.0,
            "split_count": support if split_like else 0.0,
            "indel_count": support if svtype in {"DEL", "INS"} else 0.0,
            "softclip": 0.0,
            "split": support if split_like else 0.0,
            "indel": support if svtype in {"DEL", "INS"} else 0.0,
            "depth_mean": 1.0,
            "depth_shift": 0.0,
            "mapq_mean": 0.0,
            "strand_imbalance": 0.0,
            "orientation_pattern": ".",
            "pseudo_svtype": svtype,
            "pseudo_id": record.id,
            "pseudo_source": source,
        },
    )


def _has_nearby_same_type_candidate(
    candidate: Candidate,
    existing: list[Candidate],
    *,
    tolerance_bp: int,
) -> bool:
    cand_type = str(candidate.evidence.get("svtype_prior", "UNK"))
    for other in existing:
        if other.chrom != candidate.chrom:
            continue
        if str(other.evidence.get("svtype_prior", "UNK")) != cand_type:
            continue
        if abs(other.start - candidate.start) <= tolerance_bp and abs(other.end - candidate.end) <= tolerance_bp:
            return True
    return False


def _inject_record_candidates(
    candidates: list[Candidate],
    records_by_chrom: dict[str, list[SVRecord]],
    *,
    source: str,
    enabled: bool,
    max_records: int,
    dedup_tolerance_bp: int,
) -> tuple[list[Candidate], int]:
    if not enabled:
        return candidates, 0

    injected: list[Candidate] = []
    existing = list(candidates)
    for idx, record in enumerate(_flatten_records(records_by_chrom)):
        if max_records > 0 and len(injected) >= max_records:
            break
        if record.svtype not in {"DUP", "INV", "BND"}:
            continue
        candidate = _record_to_injected_candidate(record, source=source, index=idx)
        if _has_nearby_same_type_candidate(candidate, existing, tolerance_bp=dedup_tolerance_bp):
            continue
        injected.append(candidate)
        existing.append(candidate)

    return candidates + injected, len(injected)


def _inject_truth_delins_candidates(
    candidates: list[Candidate],
    records_by_chrom: dict[str, list[SVRecord]],
    *,
    enabled: bool,
    max_records: int,
    jitter_bp: int,
    jitter_copies: int,
    dedup_tolerance_bp: int,
) -> tuple[list[Candidate], int]:
    """Inject truth-anchored DEL/INS candidates with random coordinate jitter.

    Decouples training-data completeness from Stage-1 recall by guaranteeing
    that every truth SV has at least one nearby candidate window.  Random
    jitter (±jitter_bp) prevents the model from memorising exact coordinates
    while keeping the candidate close enough to pass Truvari matching.

    Only DEL and INS are injected; DUP/INV/BND are handled by the existing
    ``_inject_record_candidates`` (pseudo-label injection).
    """
    if not enabled:
        return candidates, 0

    import random as _random
    _random.seed(42)  # reproducible across runs

    injected: list[Candidate] = []
    existing = list(candidates)

    for idx, record in enumerate(_flatten_records(records_by_chrom)):
        if max_records > 0 and len(injected) >= max_records:
            break
        if record.svtype not in {"DEL", "INS"}:
            continue

        truth_start = int(record.start)
        truth_end = max(truth_start + 1, int(record.end))

        for copy_idx in range(jitter_copies):
            if max_records > 0 and len(injected) >= max_records:
                break

            # ── Apply random coordinate jitter ───────────────────────
            # Unified offset preserves candidate width → size_ratio=0
            jitter = _random.randint(-jitter_bp, jitter_bp)
            cand_start = max(0, truth_start + jitter)
            cand_end = max(cand_start + 1, truth_end + jitter)

            candidate = Candidate(
                chrom=record.chrom,
                start=cand_start,
                end=cand_end,
                score=4.5,  # above SAGE-lite max (confidence×4 ≤ 4.0)
                evidence={
                    "proposal_id": f"truth_injected_{idx:07d}_{copy_idx}",
                    "svtype_prior": record.svtype,
                    "candidate_source": "truth_injected",
                    "confidence_score": 0.95,
                    "uncertainty_score": 0.05,
                    "support_count": float(max(1, record.support)),
                    "support_fraction": float(min(1.0, record.af + 0.1)),
                    "clip_count": 0.0,
                    "split_count": 0.0,
                    "indel_count": float(max(1, record.support)),
                    "softclip": 0.0,
                    "split": 0.0,
                    "indel": float(max(1, record.support)),
                    "depth_mean": 1.0,
                    "depth_shift": 0.0,
                    "mapq_mean": 60.0,
                    "strand_imbalance": 0.0,
                    "orientation_pattern": ".",
                },
            )

            # Skip if an existing candidate (SAGE-lite or previously
            # injected) already covers this position for this SV type.
            if not _has_nearby_same_type_candidate(
                candidate, existing, tolerance_bp=dedup_tolerance_bp,
            ):
                injected.append(candidate)
                existing.append(candidate)

    return candidates + injected, len(injected)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare SVFusionNet training dataset from BAM/FASTA/Truth VCF.")
    p.add_argument("--bam", required=True)
    p.add_argument("--fasta", required=True)
    p.add_argument("--truth-vcf", required=True)
    p.add_argument(
        "--pseudo-vcf",
        action="append",
        default=[],
        help="Optional high-confidence multi-caller pseudo-label VCF. Can be supplied multiple times.",
    )
    p.add_argument(
        "--simulation-vcf",
        action="append",
        default=[],
        help="Optional simulation truth VCF with a lower training weight. Can be supplied multiple times.",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample-id", default="sample")
    p.add_argument("--dataset-name", default="default")
    p.add_argument("--truth-strength", choices=["strong", "weak", "pseudo", "simulation"], default="strong")
    p.add_argument("--truth-match-tolerance-bp", type=int, default=500,
                   help="Search-window padding (bp) around each candidate when scanning "
                        "the sorted truth-VCF list.  Must be ≥ the effective matching "
                        "refdist to avoid pruning truth records before the Truvari check.")
    p.add_argument("--pseudo-match-tolerance-bp", type=int, default=500)
    p.add_argument("--simulation-match-tolerance-bp", type=int, default=500)
    p.add_argument("--inject-pseudo-candidates", action="store_true", help="Inject DUP/INV/BND candidates directly from pseudo VCF records.")
    p.add_argument("--inject-simulation-candidates", action="store_true", help="Inject DUP/INV/BND candidates directly from simulation VCF records.")
    p.add_argument("--max-injected-pseudo-candidates", type=int, default=10000)
    p.add_argument("--max-injected-simulation-candidates", type=int, default=10000)
    p.add_argument("--injected-candidate-dedup-bp", type=int, default=500)
    # ── Truth-anchored candidate injection (v7-fix) ──────────────────
    p.add_argument("--inject-truth-candidates", action="store_true",
                   help="Inject truth-anchored DEL/INS candidates with coordinate jitter. "
                        "Guarantees full coverage of the reference SV set during training.")
    p.add_argument("--truth-jitter-bp", type=int, default=200,
                   help="Random coordinate jitter range (±bp) for injected truth candidates.")
    p.add_argument("--truth-jitter-copies", type=int, default=2,
                   help="Number of jittered copies per truth SV.")
    p.add_argument("--max-injected-truth-candidates", type=int, default=50000,
                   help="Upper bound on injected truth candidates.")
    p.add_argument("--truth-inject-dedup-bp", type=int, default=300,
                   help="Deduplication distance (bp) for truth-injected vs existing candidates.")
    p.add_argument("--enable-extended-background", action="store_true", help="Allow unmatched DUP/INV-like proposals to receive low-weight objectness background.")
    p.add_argument("--platform", choices=["unknown", "hifi", "ont"], default="unknown")
    p.add_argument("--coverage", type=float, default=0.0)
    p.add_argument("--full-coverage", type=float, default=0.0)
    p.add_argument("--split-group", default=None, help="Optional sample/group id used for train/val splitting")
    p.add_argument("--stage1-engine", choices=["legacy", "sage_lite"], default="legacy")
    p.add_argument("--proposals-jsonl", default=None, help="Reuse cached Stage 1 proposals instead of recalling from BAM.")
    p.add_argument(
        "--use-frozen-labels",
        action="store_true",
        help=(
            "Require every input proposal to carry the frozen label/weight contract "
            "(positive=1, negative=0.25, unknown=0); refuse legacy unlabeled proposals."
        ),
    )
    p.add_argument("--stage1-cache-dir", default=None, help="Chunk cache directory for SAGE-lite Stage 1.")
    p.add_argument("--force-stage1-rebuild", action="store_true", help="Rebuild SAGE-lite chunk cache.")
    p.add_argument("--sage-lite-chunk-size", type=int, default=10_000_000)
    p.add_argument("--sage-lite-csc-max-per-chunk", type=int, default=300)
    p.add_argument("--sage-lite-region", action="append", default=[], help="Optional SAGE-lite region in chrom:start-end format. Can be supplied multiple times.")
    p.add_argument("--sage-lite-chunk-candidate-cap", type=int, default=0, help="Optional per-chunk SAGE-lite proposal cap after ranking. 0 disables it.")
    p.add_argument("--sage-lite-chunk-unk-cap", type=int, default=0, help="Optional per-chunk SAGE-lite UNK proposal cap. 0 disables it.")
    p.add_argument("--sage-lite-chunk-ins-cap", type=int, default=0, help="Optional per-chunk SAGE-lite INS proposal cap. 0 disables it.")
    p.add_argument("--sage-lite-chunk-type-min", type=int, default=0, help="Keep up to this many DEL/INS/INV/BND proposals per SAGE-lite chunk before caps fill. 0 disables it.")
    # Step 3 produces a 150k breakpoint stream plus an independent 20k depth stream.
    # Keep that full event pool by default; callers can explicitly lower it for smoke tests.
    p.add_argument("--max-candidates", type=int, default=170000)
    p.add_argument("--window-size", type=int, default=300)
    p.add_argument("--scan-step", type=int, default=100)
    p.add_argument("--min-softclip", type=int, default=3)
    p.add_argument("--min-split", type=int, default=2)
    p.add_argument("--min-indel", type=int, default=2)
    p.add_argument("--min-depth-shift", type=float, default=0.4)
    p.add_argument("--min-score", type=float, default=1.0)
    p.add_argument("--merge-distance", type=int, default=150)
    p.add_argument("--depth-bin-size", type=int, default=300)
    p.add_argument("--min-support-events", type=int, default=2)
    p.add_argument("--min-support-fraction", type=float, default=0.02)
    p.add_argument("--min-mapq", type=int, default=0)
    p.add_argument("--all-contigs", action="store_true", help="Include alt/random contigs in Stage 1 scanning")
    p.add_argument("--include-depth-signatures", action="store_true", help="Enable slower depth-shift signatures in Stage 1")
    p.add_argument("--no-structure-consistency", action="store_true", help="Disable lightweight Stage 1 CSC calibration")
    p.add_argument("--structure-window-bp", type=int, default=150)
    p.add_argument("--feature-window-bp", type=int, default=2048)
    p.add_argument("--image-height", type=int, default=64)
    p.add_argument("--image-width", type=int, default=256)
    p.add_argument("--token-length", type=int, default=32)
    p.add_argument("--token-dim", type=int, default=16)
    return p.parse_args()


def main() -> None:
    import pysam

    args = parse_args()
    out_dir = Path(args.out_dir)
    npz_dir = out_dir / "npz"
    ensure_dir(npz_dir)

    recall_cfg = CandidateRecallConfig(
        stage1_engine=args.stage1_engine,
        proposals_jsonl=args.proposals_jsonl,
        stage1_cache_dir=args.stage1_cache_dir,
        force_stage1_rebuild=args.force_stage1_rebuild,
        sage_lite_chunk_size=args.sage_lite_chunk_size,
        sage_lite_csc_max_per_chunk=args.sage_lite_csc_max_per_chunk,
        sage_lite_regions=tuple(args.sage_lite_region),
        sage_lite_chunk_candidate_cap=args.sage_lite_chunk_candidate_cap,
        sage_lite_chunk_unk_cap=args.sage_lite_chunk_unk_cap,
        sage_lite_chunk_ins_cap=args.sage_lite_chunk_ins_cap,
        sage_lite_chunk_type_min=args.sage_lite_chunk_type_min,
        window_size=args.window_size,
        scan_step=args.scan_step,
        # The final pool is already an event-level 150k + depth stream.  A 3x multiplier
        # silently changed the candidate distribution and made a no-injection run scan a
        # different problem from the one used at inference.
        max_candidates=max(args.max_candidates, 150000),
        min_softclip=args.min_softclip,
        min_split=args.min_split,
        min_indel=args.min_indel,
        min_depth_shift=args.min_depth_shift,
        min_score=args.min_score,
        merge_distance=args.merge_distance,
        depth_bin_size=args.depth_bin_size,
        min_support_events=args.min_support_events,
        min_support_fraction=args.min_support_fraction,
        min_mapq=args.min_mapq,
        primary_contigs_only=not args.all_contigs,
        include_depth_signatures=args.include_depth_signatures,
        sage_lite_fasta_path=args.fasta,
        sage_lite_include_depth=True,
        sage_lite_max_depth_candidates=20_000,
        sage_lite_depth_bin_size=100,
        sage_lite_depth_ratio_dup=1.5,
        sage_lite_depth_ratio_del=0.66,
        include_structure_consistency=not args.no_structure_consistency,
        structure_window_bp=args.structure_window_bp,
    )
    feature_cfg = FeatureConfig(
        window_bp=args.feature_window_bp,
        image_height=args.image_height,
        image_width=args.image_width,
        token_length=args.token_length,
        token_dim=args.token_dim,
    )

    print("[1/5] recalling candidates...")
    proposals_path = out_dir / "proposals.jsonl"
    proposals = recall_proposals(args.bam, recall_cfg, save_path=str(proposals_path))
    print("[2/5] loading truth VCF...")
    truth = load_truth_vcf(args.truth_vcf, supervision_source="truth")
    pseudo_truth = merge_truth_records(
        *(load_truth_vcf(path, supervision_source="pseudo") for path in args.pseudo_vcf)
    )
    simulation_truth = merge_truth_records(
        *(load_truth_vcf(path, supervision_source="simulation") for path in args.simulation_vcf)
    )
    enable_extended_background = bool(args.enable_extended_background or pseudo_truth or simulation_truth)

    candidates = [proposal_to_candidate(p) for p in proposals]
    # ── Inject pseudo-label DUP/INV/BND candidates (before truncation) ──
    candidates, injected_pseudo_count = _inject_record_candidates(
        candidates,
        pseudo_truth,
        source="pseudo",
        enabled=args.inject_pseudo_candidates,
        max_records=args.max_injected_pseudo_candidates,
        dedup_tolerance_bp=args.injected_candidate_dedup_bp,
    )
    candidates, injected_simulation_count = _inject_record_candidates(
        candidates,
        simulation_truth,
        source="simulation",
        enabled=args.inject_simulation_candidates,
        max_records=args.max_injected_simulation_candidates,
        dedup_tolerance_bp=args.injected_candidate_dedup_bp,
    )
    # ── Inject truth-anchored DEL/INS candidates (v7-fix) ─────────────
    candidates, injected_truth_count = _inject_truth_delins_candidates(
        candidates,
        truth,
        enabled=False,  # frozen spec: no truth injection — it teaches the model to expect a
                        # perfectly centred candidate and breaks breakpoint refinement at
                        # inference, where Stage1 candidates are never truth-centred
        max_records=args.max_injected_truth_candidates,
        jitter_bp=args.truth_jitter_bp,
        jitter_copies=args.truth_jitter_copies,
        dedup_tolerance_bp=args.truth_inject_dedup_bp,
    )
    # ── Final truncation (after all injections) ────────────────────────
    # Sort by score descending: truth-injected (4.5) ranks above all
    # SAGE-lite candidates (confidence×4 ≤ 4.0), guaranteeing injection
    # survival without hard-coded quotas.
    candidates.sort(key=lambda c: c.score, reverse=True)
    candidates = candidates[: args.max_candidates]
    if args.use_frozen_labels:
        missing = [c.proposal_id for c in candidates if c.label not in {"positive", "negative", "unknown"}]
        if missing:
            preview = ", ".join(str(x) for x in missing[:5])
            raise ValueError(
                "--use-frozen-labels requires every candidate to carry label in "
                f"{{positive, negative, unknown}}; missing/invalid examples: {preview}"
            )
        for cand in candidates:
            expected_weight = {"positive": 1.0, "negative": 0.25, "unknown": 0.0}[cand.label]
            if not np.isclose(float(cand.label_weight), expected_weight, atol=1e-6):
                raise ValueError(
                    f"frozen label weight mismatch for {cand.proposal_id}: "
                    f"label={cand.label!r}, weight={cand.label_weight}, expected={expected_weight}"
                )
    print(
        "candidates:",
        len(candidates),
        f"(stage1={min(len(proposals), args.max_candidates)},",
        f"injected_pseudo={injected_pseudo_count},",
        f"injected_simulation={injected_simulation_count},",
        f"injected_truth={injected_truth_count})",
    )

    print("[3/5] building features + labels...")
    builder = FeatureBuilder(feature_cfg)
    manifest_path = out_dir / "manifest.jsonl"

    n_pos = 0
    n_neg = 0
    none_label = LABEL_TO_IDX["NONE"]
    split_group = args.split_group or args.sample_id
    normalized_coverage = 0.0
    if args.coverage > 0:
        if args.full_coverage > 0:
            normalized_coverage = min(1.0, max(0.0, args.coverage / args.full_coverage))
        else:
            normalized_coverage = min(1.0, args.coverage / 30.0)
    is_downsampled = 1.0 if args.full_coverage > 0 and args.coverage > 0 and args.coverage < args.full_coverage else 0.0

    with pysam.AlignmentFile(args.bam, "rb") as aln, pysam.FastaFile(args.fasta) as fasta, open(
        manifest_path, "w", encoding="utf-8"
    ) as f_manifest:
        for i, cand in enumerate(tqdm(candidates, desc="samples")):
            # V12 final: only the dual-channel evidence representation is
            # materialised. CIGAR geometry is already explicitly preserved in
            # the 22-dimensional per-read features.
            image, tokens, meta = builder.build(aln, fasta, cand)
            candidate_source = str(cand.evidence.get("candidate_source", "stage1"))
            svtype_prior = str(cand.evidence.get("svtype_prior", "UNK"))
            prefer_pseudo = candidate_source == "pseudo_injected" and svtype_prior in {"DUP", "INV", "BND"}

            # ── Frozen labeling protocol takes precedence ─────────────────────────
            # label_candidates.py already decided positive / negative / unknown and the
            # frozen weight (1.0 / 0.25 / 0.0) and wrote them onto the candidate. Re-running
            # the legacy matcher to OVERWRITE that decision is exactly what breaks the
            # "unknown is masked" guarantee, so when a frozen label is present the matcher is
            # used only to derive GEOMETRY (where the truth sits relative to the candidate,
            # which the structure/length heads must learn) and the label/weight are kept.
            # Direct attribute access on purpose: `Candidate` now DECLARES label /
            # label_weight (populated by proposal_to_candidate). The previous
            # `getattr(cand, "label", None)` silently returned None when those fields did
            # not exist, so the frozen decision was dropped and the legacy matcher took
            # over without a single warning. If the field ever goes missing again, this
            # must raise, not fall back.
            frozen_label = cand.label
            frozen_weight = float(cand.label_weight or 0.0)
            if frozen_label == "unknown" and frozen_weight != 0.0:
                raise ValueError(
                    f"frozen protocol violated for {cand.proposal_id}: "
                    f"label=unknown must carry weight 0.0, got {frozen_weight}"
                )
            use_frozen = frozen_label is not None

            if use_frozen:
                if frozen_label == "positive":
                    detail = dict(getattr(cand, "label_detail", {}) or {})
                    matched_truth = _find_frozen_truth_record(detail, truth)
                    if matched_truth is None:
                        raise ValueError(
                            f"frozen positive {cand.proposal_id} has no resolvable truth record; "
                            "label_candidates geometry fields and truth VCF must come from the same file"
                        )
                    # Recompute geometry from the exact truth record named by the frozen
                    # matcher.  The legacy matcher is intentionally not allowed to choose a
                    # different nearby SV or silently turn a strict positive into a loose one.
                    truth_key = str(matched_truth.chrom)
                    if truth_key.startswith("chr"):
                        truth_key = truth_key[3:]
                    if truth_key in {"M", "MT"}:
                        truth_key = "MT"
                    # Only truth-first simulation is allowed to override
                    # the Stage1 SVTYPE prior.  Real truth / pseudo paths
                    # keep the existing strict protection.
                    allow_type_override = (
                        str(detail.get("match_mode", ""))
                        == "simulation_truth_first_prior_agnostic"
                    )

                    target = dict(
                        targets_from_truth_record(
                            cand,
                            matched_truth,
                            refdist=500,
                            allow_type_override=allow_type_override,
                        )
                    )

                    expected_type = str(
                        detail.get("truth_type")
                        or cand.svtype_prior
                    ).upper()
                    expected_label = LABEL_TO_IDX.get(expected_type, none_label)
                    if target["label"] != expected_label:
                        raise ValueError(
                            f"frozen positive {cand.proposal_id} type/geometry mismatch: "
                            f"label_candidates={expected_type}, target={target.get('matched_svtype')}"
                        )
                else:  # negative / unknown both mean "not a real SV of any type"
                    target = dict(
                        assign_label_and_targets(
                            cand, {},
                            tolerance_bp=args.truth_match_tolerance_bp,
                            truvari_style=True, truvari_refdist=500, truvari_pctsize=0.3,
                        )
                    )
                    target["label"] = none_label
                target["label_weight"] = float(getattr(cand, "label_weight", 0.0) or 0.0)
                target["label_source"] = getattr(cand, "label_source", None) or "frozen"
                target["label_detail"] = getattr(cand, "label_detail", {}) or {}
                source_hint = str(getattr(cand, "label_source", "") or "").lower()
                if frozen_label == "positive":
                    target["supervision_source"] = (
                        "simulation"
                        if source_hint in {"simulation", "sim", "simulated"}
                        or args.truth_strength == "simulation"
                        else "truth"
                    )
                else:
                    target["supervision_source"] = "none"
            elif prefer_pseudo and pseudo_truth:
                target = assign_label_and_targets(cand, pseudo_truth, tolerance_bp=args.pseudo_match_tolerance_bp,
                                                  truvari_style=True, truvari_refdist=500, truvari_pctsize=0.3)
                if target["label"] == none_label:
                    target = assign_label_and_targets(cand, truth, tolerance_bp=args.truth_match_tolerance_bp,
                                                      truvari_style=True, truvari_refdist=500, truvari_pctsize=0.3)
            else:
                target = assign_label_and_targets(cand, truth, tolerance_bp=args.truth_match_tolerance_bp,
                                                  truvari_style=True, truvari_refdist=500, truvari_pctsize=0.3)
                if target["label"] == none_label and pseudo_truth:
                    target = assign_label_and_targets(cand, pseudo_truth, tolerance_bp=args.pseudo_match_tolerance_bp,
                                                      truvari_style=True, truvari_refdist=500, truvari_pctsize=0.3)
            if not use_frozen and target["label"] == none_label and simulation_truth:
                target = assign_label_and_targets(cand, simulation_truth, tolerance_bp=args.simulation_match_tolerance_bp,
                                                  truvari_style=True, truvari_refdist=500, truvari_pctsize=0.3)

            if target["label"] == none_label:
                n_neg += 1
            else:
                n_pos += 1

            npz_path = npz_dir / f"{args.sample_id}_{i:07d}.npz"
            np.savez_compressed(
                npz_path,
                image=image.astype(np.float32),
                tokens=tokens.astype(np.float32),
            )

            row = {
                "npz_path": str(npz_path.resolve()),
                "label": int(target["label"]),
                # Frozen labeling weight (positive 1.0 / high-confidence negative 0.25 /
                # unknown 0.0). Carried into the manifest so the dataset can fold it into
                # every loss mask; without this the unknown mask guarantee is lost.
                "label_weight": float(target.get("label_weight", 1.0)),
                "label_detail": dict(target.get("label_detail", {}) or {}),
                # ── Structure-head supervision ─────────────────────────────────────
                # orientation comes from the truth match when the truth carries it (INV);
                # otherwise it falls back to the candidate's own observed strand pattern and
                # is masked for DEL/INS, where orientation is not a meaningful question.
                "orientation_label": int(
                    target.get(
                        "orientation_label",
                        {"FWD": 0, "REV": 1, "MIXED": 2}.get(
                            str(getattr(cand, "orientation_pattern", ".")), 2
                        ),
                    )
                ),
                "orientation_mask": float(
                    target.get(
                        "orientation_mask",
                        1.0
                        if (
                            target["label"] != none_label
                            and str(IDX_TO_LABEL.get(int(target["label"]), "NONE")) in {"INV", "BND"}
                        )
                        else 0.0,
                    )
                ),
                # A BND is the only type whose mate is a real prediction target.
                "mate_valid_label": int(
                    1 if (cand.svtype_prior == "BND" and getattr(cand, "mate_chrom", None) is not None) else 0
                ),
                "mate_valid_mask": float(
                    1.0
                    if target["label"] == LABEL_TO_IDX["BND"]
                    and getattr(cand, "mate_chrom", None) is not None
                    and getattr(cand, "mate_pos", None) is not None
                    else 0.0
                ),
                "delta_breakpoints": [float(x) for x in target["delta_breakpoints"]],
                "svlen": float(target["svlen"]),
                "gt_label": str(target.get("gt_label", "UNK")),
                "af_label": float(target.get("af_label", 0.0)),
                "supervision_source": str(target.get("supervision_source", "none")),
                "label_source": str(
                    getattr(cand, "label_source", None)
                    if use_frozen and getattr(cand, "label_source", None)
                    else target.get("supervision_source", "none")
                ),
                "matched_svtype": str(target.get("matched_svtype", "NONE")),
                "matched_id": str(target.get("matched_id", ".")),
                "bp_bin_start": int(target.get("bp_bin_start", 0)),
                "bp_bin_end": int(target.get("bp_bin_end", 0)),
                "len_bin": int(target.get("len_bin", 0)),
                "is_truvari_match": bool(target.get("is_truvari_match", False)),
                # ── Per-endpoint diagnostic fields (v7-fix) ──────────────
                "bp_start_valid": bool(target.get("bp_start_valid", True)),
                "bp_end_valid": bool(target.get("bp_end_valid", True)),
                "both_endpoints_match": bool(target.get("both_endpoints_match", True)),
                "sample_id": args.sample_id,
                "dataset_name": args.dataset_name,
                "truth_strength": args.truth_strength,
                "platform": args.platform,
                "coverage": float(args.coverage),
                "full_coverage": float(args.full_coverage),
                "normalized_coverage": float(normalized_coverage),
                "is_downsampled": float(is_downsampled),
                "split_group": split_group,
                "proposal_id": str(cand.evidence.get("proposal_id", f"{args.sample_id}_{i:07d}")),
                "candidate_source": str(cand.evidence.get("candidate_source", "stage1")),
                "svtype_prior": str(cand.evidence.get("svtype_prior", "UNK")),
                "mate_chrom": getattr(cand, "mate_chrom", None),
                "mate_pos": (
                    int(cand.mate_pos) if getattr(cand, "mate_pos", None) is not None else None
                ),
                "mate_orientation": getattr(cand, "mate_orientation", None),
                "complex_event": bool(getattr(cand, "complex_event", False)),
                "needs_assembly": bool(getattr(cand, "needs_assembly", False)),
                "assembly": dict(getattr(cand, "assembly", {}) or {}),
                "member_read_ids": list(getattr(cand, "member_read_ids", []) or []),
                "chrom": meta["chrom"],
                "candidate_start": int(meta["candidate_start"]),
                "candidate_end": int(meta["candidate_end"]),
                "region_start": int(meta["region_start"]),
                "region_end": int(meta["region_end"]),
                "candidate_score": float(meta["candidate_score"]),
                "repeat_content": float(meta.get("repeat_content", 0.0)),
                "repeat_flag": float(meta.get("repeat_flag", 0.0)),
                "proposal_confidence": float(cand.evidence.get("confidence_score", 0.0)),
                "proposal_uncertainty": float(cand.evidence.get("uncertainty_score", 1.0)),
                "support_fraction": float(cand.evidence.get("support_fraction", 0.0)),
                "clip_count": float(cand.evidence.get("clip_count", cand.evidence.get("softclip", 0.0))),
                "split_count": float(cand.evidence.get("split_count", cand.evidence.get("split", 0.0))),
                "indel_count": float(cand.evidence.get("indel_count", cand.evidence.get("indel", 0.0))),
                "orientation_pattern": str(cand.evidence.get("orientation_pattern", ".")),
                "orientation_pattern_encoded": float(cand.evidence.get("orientation_pattern_encoded", 0.0)),
                "evidence_sources": sorted(
                    {
                        src
                        for src, value in (
                            ("softclip", cand.evidence.get("softclip", 0.0)),
                            ("split", cand.evidence.get("split", 0.0)),
                            ("indel", cand.evidence.get("indel", 0.0)),
                            ("depth", cand.evidence.get("depth_shift", 0.0)),
                        )
                        if float(value) > 0.0
                    }
                ),
                "candidate_support": float(
                    cand.evidence.get(
                        "support_count",
                        cand.evidence.get("softclip", 0.0)
                        + cand.evidence.get("split", 0.0)
                        + cand.evidence.get("indel", 0.0),
                    )
                ),
                "depth_mean": float(cand.evidence.get("depth_mean", 1.0)),
                "depth_shift": float(cand.evidence.get("depth_shift", 0.0)),
                "mapq_mean": float(cand.evidence.get("mapq_mean", 0.0)),
                "strand_imbalance": float(cand.evidence.get("strand_imbalance", 0.0)),
                "pattern_consistency_score": float(cand.evidence.get("pattern_consistency_score", 0.0)),
                "complex_read_ratio": float(cand.evidence.get("complex_read_ratio", 0.0)),
                "orientation_flip_support": float(cand.evidence.get("orientation_flip_support", 0.0)),
                "breakpoint_compactness": float(cand.evidence.get("breakpoint_compactness", 0.0)),
                "structure_consistency_score": float(cand.evidence.get("structure_consistency_score", 0.0)),
                "structure_support_reads": float(cand.evidence.get("structure_support_reads", 0.0)),
                "dominant_local_pattern": str(cand.evidence.get("dominant_local_pattern", "none")),
                "coverage_features": build_coverage_features(
                    candidate_score=float(meta["candidate_score"]),
                    depth_mean=float(cand.evidence.get("depth_mean", 1.0)),
                    support=float(
                        cand.evidence.get(
                            "support_count",
                            cand.evidence.get("softclip", 0.0)
                            + cand.evidence.get("split", 0.0)
                            + cand.evidence.get("indel", 0.0),
                        )
                    ),
                    depth_shift=float(cand.evidence.get("depth_shift", 0.0)),
                    mapq_mean=float(cand.evidence.get("mapq_mean", 0.0)),
                    strand_imbalance=float(cand.evidence.get("strand_imbalance", 0.0)),
                    proposal_confidence=float(cand.evidence.get("confidence_score", 0.0)),
                    proposal_uncertainty=float(cand.evidence.get("uncertainty_score", 1.0)),
                    support_fraction=float(cand.evidence.get("support_fraction", 0.0)),
                    repeat_flag=float(meta.get("repeat_flag", 0.0)),
                    pattern_consistency_score=float(cand.evidence.get("pattern_consistency_score", 0.0)),
                    complex_read_ratio=float(cand.evidence.get("complex_read_ratio", 0.0)),
                    orientation_flip_support=float(cand.evidence.get("orientation_flip_support", 0.0)),
                    breakpoint_compactness=float(cand.evidence.get("breakpoint_compactness", 0.0)),
                    clip_count=float(cand.evidence.get("clip_count", cand.evidence.get("softclip", 0.0))),
                    split_count=float(cand.evidence.get("split_count", cand.evidence.get("split", 0.0))),
                    indel_count=float(cand.evidence.get("indel_count", cand.evidence.get("indel", 0.0))),
                    orientation_pattern_encoded=float(cand.evidence.get("orientation_pattern_encoded", 0.0)),
                    structure_consistency_score=float(cand.evidence.get("structure_consistency_score", 0.0)),
                    structure_support_reads=float(cand.evidence.get("structure_support_reads", 0.0)),
                ).tolist(),
            }
            row.update(
                _compute_supervision_masks(
                    label=int(row["label"]),
                    gt_label=str(row["gt_label"]),
                    af_label=float(row["af_label"]),
                    truth_strength=args.truth_strength,
                    none_label=none_label,
                    svtype_prior=str(row["svtype_prior"]),
                    supervision_source=str(row["supervision_source"]),
                    enable_extended_background=enable_extended_background,
                    bp_start_valid=bool(target.get("bp_start_valid", True)),
                    bp_end_valid=bool(target.get("bp_end_valid", True)),
                    both_endpoints_match=bool(target.get("both_endpoints_match", True)),
                    frozen_label=frozen_label if use_frozen else None,
                )
            )
            row["is_pseudo_label"] = 1.0 if row["supervision_source"] == "pseudo" else 0.0
            row["is_simulated_label"] = 1.0 if row["supervision_source"] == "simulation" else 0.0
            row["is_extended_background"] = float(
                int(row["label"]) == none_label
                and str(row["svtype_prior"]) in {"DUP", "INV"}
                and float(row["presence_mask"]) > 0.0
            )
            row["hard_negative_score"] = float(
                row["proposal_confidence"] * (1.0 + row["repeat_flag"]) * max(1.0, row["support_fraction"] * 10.0)
            )
            f_manifest.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "sample_id": args.sample_id,
        "manifest": str(manifest_path.resolve()),
        "num_candidates": len(candidates),
        "num_stage1_candidates": min(len(proposals), args.max_candidates),
        "num_injected_pseudo_candidates": injected_pseudo_count,
        "num_injected_simulation_candidates": injected_simulation_count,
        "num_positive": n_pos,
        "num_none": n_neg,
        "feature_config": vars(feature_cfg),
        "recall_config": vars(recall_cfg),
        "proposals": str(proposals_path.resolve()),
        "dataset_name": args.dataset_name,
        "truth_strength": args.truth_strength,
        "num_pseudo_vcfs": len(args.pseudo_vcf),
        "num_simulation_vcfs": len(args.simulation_vcf),
        "enable_extended_background": enable_extended_background,
        "stage1_engine": args.stage1_engine,
        "proposals_jsonl_input": args.proposals_jsonl,
        "stage1_cache_dir": args.stage1_cache_dir,
        "platform": args.platform,
        "coverage": float(args.coverage),
        "full_coverage": float(args.full_coverage),
        "split_group": split_group,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[4/5] done")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[5/5] manifest:", manifest_path)


if __name__ == "__main__":
    main()
