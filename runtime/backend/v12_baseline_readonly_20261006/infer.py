#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svfusionnet.constants import GT_LABELS
from svfusionnet.data.dataset import COVERAGE_FEATURE_DIM
from svfusionnet.data.feature_builder import FeatureBuilder, FeatureConfig
from svfusionnet.data.vcf_utils import write_vcf
from svfusionnet.inference import infer_candidates
from svfusionnet.models import SVFusionNet
from svfusionnet.utils import ensure_dir


@dataclass
class Candidate:
    chrom: str
    start: int
    end: int
    score: float
    evidence: Dict[str, float] = field(default_factory=dict)
    proposal_id: str = ""
    svtype_prior: str = "UNK"
    orientation_pattern: str = "."
    mate_chrom: str | None = None
    mate_pos: int | None = None
    mate_orientation: str | None = None
    member_read_ids: list[str] = field(default_factory=list)
    assembly: dict = field(default_factory=dict)
    complex_event: bool = False
    needs_assembly: bool = False

    @property
    def center(self) -> int:
        return (self.start + self.end) // 2


def load_candidates_from_jsonl(path: str) -> list[Candidate]:
    candidates: list[Candidate] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            evidence = dict(row.get("evidence", {}))
            evidence.update(
                {
                    "proposal_id": row.get("proposal_id"),
                    "svtype_prior": row.get("svtype_prior"),
                    "support_count": float(row.get("support_count", 0.0)),
                    "support_fraction": float(row.get("support_fraction", 0.0)),
                    "clip_count": float(row.get("clip_count", 0.0)),
                    "split_count": float(row.get("split_count", 0.0)),
                    "indel_count": float(row.get("indel_count", 0.0)),
                    "confidence_score": float(row.get("confidence_score", 0.0)),
                    "uncertainty_score": float(row.get("uncertainty_score", 0.0)),
                    "orientation_pattern": row.get("orientation_pattern", ""),
                    "depth_ratio": float(row.get("depth_ratio", evidence.get("depth_ratio", 0.0)) or 0.0),
                }
            )
            mate_pos = row.get("mate_pos")
            candidates.append(
                Candidate(
                    chrom=row["chrom"],
                    start=int(row["start"]),
                    end=int(row["end"]),
                    score=float(row.get("confidence_score", row.get("score", 0.0)) * 4.0),
                    evidence=evidence,
                    proposal_id=str(row.get("proposal_id", "")),
                    svtype_prior=str(row.get("svtype_prior", "UNK")),
                    orientation_pattern=str(row.get("orientation_pattern", ".")),
                    mate_chrom=row.get("mate_chrom"),
                    mate_pos=int(mate_pos) if mate_pos is not None else None,
                    mate_orientation=row.get("mate_orientation"),
                    member_read_ids=list(row.get("member_read_ids", [])),
                    assembly=dict(row.get("assembly", {}) or {}),
                    complex_event=bool(row.get("complex_event", False)),
                    needs_assembly=bool(row.get("needs_assembly", False)),
                )
            )
    return candidates


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference with SVFusionNet caller.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--bam", required=True)
    p.add_argument("--fasta", required=True)
    p.add_argument("--out-vcf", required=True)
    p.add_argument("--sample-name", default="SAMPLE", help="Sample column name written to the output VCF.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--feature-workers", type=int, default=1, help="Parallel CPU workers for exact FeatureBuilder execution; 1 preserves canonical sequential inference.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-candidates", type=int, default=170000)
    p.add_argument("--stage1-engine", choices=["legacy", "sage_lite"], default="legacy")
    p.add_argument("--proposals-jsonl", default=None, help="Reuse cached Stage 1 proposals instead of recalling from BAM.")
    p.add_argument("--stage1-cache-dir", default=None, help="Chunk cache directory for SAGE-lite Stage 1.")
    p.add_argument("--force-stage1-rebuild", action="store_true", help="Rebuild SAGE-lite chunk cache.")
    p.add_argument("--sage-lite-chunk-size", type=int, default=10_000_000)
    p.add_argument("--sage-lite-csc-max-per-chunk", type=int, default=300)
    p.add_argument("--sage-lite-region", action="append", default=[], help="Optional SAGE-lite region in chrom:start-end format. Can be supplied multiple times.")
    p.add_argument("--sage-lite-chunk-candidate-cap", type=int, default=0, help="Optional per-chunk SAGE-lite proposal cap after ranking. 0 disables it.")
    p.add_argument("--sage-lite-chunk-unk-cap", type=int, default=0, help="Optional per-chunk SAGE-lite UNK proposal cap. 0 disables it.")
    p.add_argument("--sage-lite-chunk-ins-cap", type=int, default=0, help="Optional per-chunk SAGE-lite INS proposal cap. 0 disables it.")
    p.add_argument("--sage-lite-chunk-type-min", type=int, default=0, help="Keep up to this many DEL/INS/INV/BND proposals per SAGE-lite chunk before caps fill. 0 disables it.")
    p.add_argument("--qual-threshold", type=float, default=5.0)
    p.add_argument("--max-none-prob", type=float, default=0.5, help="Filter candidates whose NONE probability exceeds this threshold.")
    p.add_argument("--min-presence-sv-prob", type=float, default=0.3, help="Minimum presence-SV probability to emit a call.")
    p.add_argument("--no-type-nms", action="store_true", help="Disable type-aware NMS post-processing.")
    p.add_argument("--nms-cluster-window", type=int, default=500, help="NMS clustering window in bp.")
    p.add_argument("--presence-threshold-del", type=float, default=None, help="Per-type presence threshold: DEL")
    p.add_argument("--presence-threshold-ins", type=float, default=None, help="Per-type presence threshold: INS")
    p.add_argument("--presence-threshold-dup", type=float, default=None, help="Per-type presence threshold: DUP")
    p.add_argument("--presence-threshold-inv", type=float, default=None, help="Per-type presence threshold: INV")
    p.add_argument("--presence-threshold-bnd", type=float, default=None, help="Per-type presence threshold: BND")
    p.add_argument("--scan-step", type=int, default=100)
    p.add_argument("--window-size", type=int, default=300)
    p.add_argument("--save-explainability", action="store_true")
    p.add_argument("--use-model-af", action="store_true", help="Use AF head output. Off by default because final main training disables AF supervision.")
    p.add_argument("--depth-bin-size", type=int, default=300)
    p.add_argument("--min-support-events", type=int, default=2)
    p.add_argument("--min-support-fraction", type=float, default=0.02)
    p.add_argument("--min-mapq", type=int, default=0)
    p.add_argument("--all-contigs", action="store_true", help="Include alt/random contigs in Stage 1 scanning")
    p.add_argument("--include-depth-signatures", action="store_true", help="Enable slower depth-shift signatures in Stage 1")
    p.add_argument("--no-structure-consistency", action="store_true", help="Disable lightweight Stage 1 CSC calibration")
    p.add_argument("--structure-window-bp", type=int, default=150)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]

    model = SVFusionNet(
        image_channels=cfg["model"]["image_channels"],
        token_dim=cfg["model"]["token_dim"],
        coverage_feature_dim=cfg["model"].get("coverage_feature_dim", COVERAGE_FEATURE_DIM),
        num_classes=cfg["model"]["num_classes"],
        num_gt_classes=cfg["model"].get("num_gt_classes", len(GT_LABELS)),
        d_model=cfg["model"]["d_model"],
        nhead=cfg["model"]["nhead"],
        num_transformer_layers=cfg["model"]["num_transformer_layers"],
        dropout=cfg["model"]["dropout"],
        use_v7=cfg["model"].get("use_v7", False),
        patch_stride=cfg["model"].get("patch_stride", 8),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    feature_cfg = FeatureConfig(
        window_bp=cfg["data"]["feature_window_bp"],
        image_channels=cfg["model"]["image_channels"],
        image_height=cfg["data"]["image_height"],
        image_width=cfg["data"]["image_width"],
        token_length=cfg["data"]["token_length"],
        token_dim=cfg["model"]["token_dim"],
        use_v7=cfg["model"].get("use_v7", False),
    )

    print("[1/4] recall candidates")
    if args.proposals_jsonl:
        candidates = load_candidates_from_jsonl(args.proposals_jsonl)
    else:
        from svfusionnet.data.candidate_recall import CandidateRecallConfig, recall_candidates

        recall_cfg = CandidateRecallConfig(
            stage1_engine=args.stage1_engine,
            proposals_jsonl=args.proposals_jsonl,
            stage1_cache_dir=args.stage1_cache_dir,
            force_stage1_rebuild=args.force_stage1_rebuild,
            sage_lite_chunk_size=args.sage_lite_chunk_size,
            sage_lite_csc_max_per_chunk=args.sage_lite_csc_max_per_chunk,
            sage_lite_regions=tuple(args.sage_lite_region),
            sage_lite_chunk_candidate_cap=args.sage_lite_chunk_candidate_cap,
            # Match the training-time TWO-STREAM candidate pool produced by
            # stage3_run_depth.py (max_candidates breakpoint + max_depth_candidates depth).
            # Without the depth stream, inference scores a smaller and differently-shaped
            # pool than the model was trained on.
            sage_lite_fasta_path=args.fasta,
            sage_lite_include_depth=True,
            sage_lite_max_depth_candidates=20000,
            sage_lite_chunk_unk_cap=args.sage_lite_chunk_unk_cap,
            sage_lite_chunk_ins_cap=args.sage_lite_chunk_ins_cap,
            sage_lite_chunk_type_min=args.sage_lite_chunk_type_min,
            window_size=args.window_size,
            scan_step=args.scan_step,
            max_candidates=args.max_candidates,
            depth_bin_size=args.depth_bin_size,
            min_support_events=args.min_support_events,
            min_support_fraction=args.min_support_fraction,
            min_mapq=args.min_mapq,
            primary_contigs_only=not args.all_contigs,
            include_depth_signatures=args.include_depth_signatures,
            include_structure_consistency=not args.no_structure_consistency,
            structure_window_bp=args.structure_window_bp,
        )
        candidates = recall_candidates(args.bam, recall_cfg)
    candidates = candidates[: args.max_candidates]
    print(f"candidates={len(candidates)}")

    print("[2/4] model inference")
    builder = FeatureBuilder(feature_cfg)
    per_type_thresh = {}
    if args.presence_threshold_del is not None:
        per_type_thresh["DEL"] = float(args.presence_threshold_del)
    if args.presence_threshold_ins is not None:
        per_type_thresh["INS"] = float(args.presence_threshold_ins)
    if args.presence_threshold_dup is not None:
        per_type_thresh["DUP"] = float(args.presence_threshold_dup)
    if args.presence_threshold_inv is not None:
        per_type_thresh["INV"] = float(args.presence_threshold_inv)
    if args.presence_threshold_bnd is not None:
        per_type_thresh["BND"] = float(args.presence_threshold_bnd)

    records, explainability = infer_candidates(
        model=model,
        device=device,
        bam_path=args.bam,
        fasta_path=args.fasta,
        candidates=candidates,
        feature_builder=builder,
        qual_threshold=args.qual_threshold,
        max_none_prob=args.max_none_prob,
        min_presence_sv_prob=args.min_presence_sv_prob,
        batch_size=args.batch_size,
        feature_workers=args.feature_workers,
        use_model_af=args.use_model_af,
        target_config=cfg.get("data", {}).get("target_normalization"),
        enable_type_nms=not args.no_type_nms,
        nms_cluster_window=args.nms_cluster_window,
        per_type_presence_thresholds=per_type_thresh if per_type_thresh else None,
    )

    print("[3/4] write VCF")
    out_path = Path(args.out_vcf)
    ensure_dir(out_path.parent)
    write_vcf(records, str(out_path), reference_fasta=args.fasta, sample_name=args.sample_name)

    if args.save_explainability:
        with open(out_path.with_suffix(".explainability.json"), "w", encoding="utf-8") as f:
            json.dump(explainability, f, ensure_ascii=False)

    print("[4/4] done")
    print(f"vcf={out_path.resolve()} records={len(records)}")


if __name__ == "__main__":
    main()
