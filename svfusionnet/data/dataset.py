from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from svfusionnet.constants import GT_TO_IDX, LABEL_TO_IDX

COVERAGE_FEATURE_DIM = 20  # Expanded from 14: added clip/split/indel counts, orientation, structure scores

# ── Step 7.1: junction-sequence evidence ────────────────────────────────────
SEQ_CHANNELS = 4        # A/C/G/T
SEQ_BREAKPOINTS = 2     # primary + secondary breakpoint
SEQ_LEN = 256           # positions from the junction
# Step 7.2 channels — dimensions must match svfusionnet.data.evidence_encoder
RULE_DIM = 7
DEPTH_BINS = 128
LINK_NODES = 16
LINK_FEATURES = 6


def _npz_or_zeros(arr, key: str, shape: tuple) -> torch.Tensor:
    """Load a legacy evidence channel, falling back to zeros.

    V12 uses image, tokens and coverage_features as its active inputs.
    seq/rule/depth_profile/link/assembly are legacy compatibility fields.

    Missing legacy channels or legacy channels with an old incompatible
    shape are represented by canonical all-zero tensors.  Core V12
    image/tokens remain strictly shape-checked in __getitem__.
    """
    if key in arr:
        value = np.asarray(arr[key], dtype=np.float32)

        if (
            value.shape == tuple(shape)
            and np.isfinite(value).all()
        ):
            return torch.from_numpy(value).float()

    return torch.zeros(
        *shape,
        dtype=torch.float32,
    )

# ── v7 feature dimensions (for reference, NPZ keys stay 'image'/'tokens') ─
# image: [PER_READ_DIM, MAX_READS] = [14, 128]  (v7) or [7, 64, 256] (v6)
# tokens: [POS_RESOLUTION, PER_POS_DIM] = [1024, 18] (v7) or [32, 16] (v6)


def normalize_delta_breakpoints(
    values: list[float] | np.ndarray,
    target_config: dict[str, Any] | None = None,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    scale = float((target_config or {}).get("delta_breakpoint_scale", 1.0) or 1.0)
    if scale > 0:
        arr = arr / scale
    return arr.astype(np.float32)


def denormalize_delta_breakpoints(
    values: list[float] | np.ndarray,
    target_config: dict[str, Any] | None = None,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    scale = float((target_config or {}).get("delta_breakpoint_scale", 1.0) or 1.0)
    if scale > 0:
        arr = arr * scale
    return arr.astype(np.float32)


def normalize_svlen_target(
    value: float,
    target_config: dict[str, Any] | None = None,
) -> np.float32:
    target_config = target_config or {}
    svlen = float(value)
    transform = str(target_config.get("svlen_transform", "none")).lower()
    scale = float(target_config.get("svlen_scale", 1.0) or 1.0)

    if transform == "log1p":
        svlen = float(np.sign(svlen) * np.log1p(abs(svlen)))

    if scale > 0:
        svlen /= scale
    return np.float32(svlen)


def denormalize_svlen_target(
    value: float,
    target_config: dict[str, Any] | None = None,
) -> float:
    target_config = target_config or {}
    svlen = float(value)
    transform = str(target_config.get("svlen_transform", "none")).lower()
    scale = float(target_config.get("svlen_scale", 1.0) or 1.0)

    if scale > 0:
        svlen *= scale

    if transform == "log1p":
        svlen = float(np.sign(svlen) * np.expm1(abs(svlen)))
    return svlen


def build_coverage_features(
    candidate_score: float = 0.0,
    depth_mean: float = 1.0,
    support: float = 0.0,
    depth_shift: float = 0.0,
    mapq_mean: float = 0.0,
    strand_imbalance: float = 0.0,
    proposal_confidence: float = 0.0,
    proposal_uncertainty: float = 1.0,
    support_fraction: float = 0.0,
    repeat_flag: float = 0.0,
    pattern_consistency_score: float = 0.0,
    complex_read_ratio: float = 0.0,
    orientation_flip_support: float = 0.0,
    breakpoint_compactness: float = 0.0,
    clip_count: float = 0.0,
    split_count: float = 0.0,
    indel_count: float = 0.0,
    orientation_pattern_encoded: float = 0.0,
    structure_consistency_score: float = 0.0,
    structure_support_reads: float = 0.0,
) -> np.ndarray:
    """Build a compact context vector that summarizes local coverage reliability.

    v6: expanded from 14 to 20 dims to include explicit read-evidence signals
    (clip_count, split_count, indel_count) that traditional callers rely on.
    """

    return np.asarray(
        [
            np.log1p(max(0.0, depth_mean)) / np.log(200.0),
            np.tanh(float(support) / 10.0),
            float(depth_shift),
            float(mapq_mean) / 60.0,
            float(strand_imbalance),
            0.0,  # candidate_score echo removed (shortcut learning)
            0.0,  # proposal_confidence echo removed (shortcut learning)
            0.0,  # proposal_uncertainty echo removed (shortcut learning)
            np.tanh(float(support_fraction) * 4.0),
            float(repeat_flag),
            float(pattern_consistency_score),
            float(complex_read_ratio),
            float(orientation_flip_support),
            float(breakpoint_compactness),
            np.tanh(float(clip_count) / 5.0),
            np.tanh(float(split_count) / 5.0),               # 15: split count
            np.tanh(float(indel_count) / 10.0),              # 16: indel count
            float(orientation_pattern_encoded),               # 17: orientation pattern
            float(structure_consistency_score),               # 18: structure consistency
            np.tanh(float(structure_support_reads) / 10.0),  # 19: structure support
        ],
        dtype=np.float32,
    )


def _normalize_coverage_features(values: np.ndarray) -> np.ndarray:
    if values.shape[0] == COVERAGE_FEATURE_DIM:
        return values.astype(np.float32)
    if values.shape[0] > COVERAGE_FEATURE_DIM:
        return values[:COVERAGE_FEATURE_DIM].astype(np.float32)

    out = np.zeros(COVERAGE_FEATURE_DIM, dtype=np.float32)
    out[: values.shape[0]] = values.astype(np.float32)
    return out


class NpzCandidateDataset(Dataset):
    """Dataset over sample-level NPZ files listed in a JSONL manifest."""

    def __init__(
        self,
        manifest_path: str,
        items: List[Dict[str, Any]] | None = None,
        target_config: Dict[str, Any] | None = None,
    ):
        self.manifest_path = manifest_path
        self.items = items if items is not None else load_manifest(manifest_path)
        self.target_config = target_config or {}
        if not self.items:
            raise ValueError(f"No samples found in manifest: {manifest_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        # -------------------------------------------------------------
        # V12 packed storage mode
        #
        # packed_path/packed_index are storage-only fields.
        # Labels, masks and all supervision still come from manifest.
        # -------------------------------------------------------------
        if (
            "packed_path" in item
            and "packed_index" in item
        ):
            packed_path = str(
                item["packed_path"]
            )

            packed_index = int(
                item["packed_index"]
            )

            cache = getattr(
                self,
                "_packed_cache",
                None,
            )

            if cache is None:
                cache = {}
                self._packed_cache = cache

            store = cache.get(
                packed_path
            )

            if store is None:
                store = np.load(
                    packed_path,
                    mmap_mode="r",
                    allow_pickle=False,
                )

                if (
                    store.ndim != 2
                    or store.shape[1] != 21248
                ):
                    raise ValueError(
                        "Invalid V12 packed store shape: "
                        f"{store.shape}; "
                        "expected [N,21248]"
                    )

                cache[
                    packed_path
                ] = store

            if not (
                0
                <= packed_index
                < store.shape[0]
            ):
                raise IndexError(
                    f"packed_index={packed_index} "
                    f"outside [0,{store.shape[0]})"
                )

            # One sample:
            # image  = 128*22    = 2816
            # tokens = 1024*18   = 18432
            #
            # Copy only this row into normal RAM.
            row = np.array(
                store[packed_index],
                dtype=np.float32,
                copy=True,
            )

            arr = {
                "image":
                    row[:2816].reshape(
                        128,
                        22,
                    ),
                "tokens":
                    row[2816:].reshape(
                        1024,
                        18,
                    ),

                # Compatibility only.
                # Current V12 active inputs are
                # image/tokens/context.
                "rule":
                    np.zeros(
                        (RULE_DIM,),
                        dtype=np.float32,
                    ),
            }

        else:
            arr = np.load(
                item["npz_path"],
                allow_pickle=False,
            )
        if "image" not in arr or "tokens" not in arr:
            raise ValueError(f"NPZ must contain required image/tokens arrays: {item['npz_path']}")
        image_value = np.asarray(arr["image"], dtype=np.float32)
        tokens_value = np.asarray(arr["tokens"], dtype=np.float32)
        if image_value.shape != (128, 22):
            raise ValueError(f"V12 requires image [128,22], got {image_value.shape}; rebuild NPZ features")
        if tokens_value.ndim != 2:
            raise ValueError(f"NPZ tokens must be rank 2 [length, dim], got {tokens_value.shape}")
        if not np.isfinite(image_value).all() or not np.isfinite(tokens_value).all():
            raise ValueError(f"NPZ image/tokens contain NaN/Inf values: {item['npz_path']}")
        none_label = LABEL_TO_IDX["NONE"]
        label = int(item["label"])
        gt_label = item.get("gt_label", "UNK")

        fine_mask = float(item.get("fine_mask", item.get("type_mask", 1.0)))
        presence_mask = float(item.get("presence_mask", fine_mask))
        group_mask = float(item.get("group_mask", fine_mask))
        bbox_mask = float(item.get("bbox_mask", 1.0 if label != none_label else 0.0))
        bp_mask = float(item.get("bp_mask", bbox_mask))
        bp_start_mask = float(item.get("bp_start_mask", bp_mask))
        bp_end_mask = float(item.get("bp_end_mask", bp_mask))
        svlen_mask = float(item.get("svlen_mask", bbox_mask))
        gt_mask = float(item.get("gt_mask", 1.0 if (label != none_label and gt_label != "UNK") else 0.0))
        af_mask = float(item.get("af_mask", 1.0 if label != none_label else 0.0))

        coverage_values = item.get(
            "coverage_features",
            build_coverage_features(
                candidate_score=float(item.get("candidate_score", 0.0)),
                depth_mean=float(item.get("depth_mean", 1.0)),
                support=float(item.get("candidate_support", 0.0)),
                depth_shift=float(item.get("depth_shift", 0.0)),
                mapq_mean=float(item.get("mapq_mean", 0.0)),
                strand_imbalance=float(item.get("strand_imbalance", 0.0)),
                proposal_confidence=float(item.get("proposal_confidence", 0.0)),
                proposal_uncertainty=float(item.get("proposal_uncertainty", 1.0)),
                support_fraction=float(item.get("support_fraction", 0.0)),
                repeat_flag=float(item.get("repeat_flag", 0.0)),
                pattern_consistency_score=float(item.get("pattern_consistency_score", 0.0)),
                complex_read_ratio=float(item.get("complex_read_ratio", 0.0)),
                orientation_flip_support=float(item.get("orientation_flip_support", 0.0)),
                breakpoint_compactness=float(item.get("breakpoint_compactness", 0.0)),
                clip_count=float(item.get("clip_count", 0.0)),
                split_count=float(item.get("split_count", 0.0)),
                indel_count=float(item.get("indel_count", 0.0)),
                orientation_pattern_encoded=float(item.get("orientation_pattern_encoded", 0.0)),
                structure_consistency_score=float(item.get("structure_consistency_score", 0.0)),
                structure_support_reads=float(item.get("structure_support_reads", 0.0)),
            ),
        )
        coverage_features = _normalize_coverage_features(np.asarray(coverage_values, dtype=np.float32))

        from svfusionnet.constants import BP_BIN_COUNT, LEN_BIN_COUNT

        bp_bin_start = int(item.get("bp_bin_start", 0))
        bp_bin_end = int(item.get("bp_bin_end", 0))
        len_bin = int(item.get("len_bin", 0))

        # ── Structure-head targets, derived from fields the manifest already carries ──
        # The residual is what the bin could not express: endpoint offset in bp from the bin
        # centre, and length in log space from the bin centre. The loss masks both out for
        # non-positive samples, so negatives contribute nothing.
        from svfusionnet.constants import bin_to_bp, bin_to_len

        raw_deltas = np.asarray(item["delta_breakpoints"], dtype=np.float32)
        from svfusionnet.constants import BP_BIN_HALF_RANGE, LEN_BIN_MIN, LEN_BIN_MAX
        bp_start_mask *= float(abs(raw_deltas[0]) <= BP_BIN_HALF_RANGE)
        bp_end_mask *= float(abs(raw_deltas[1]) <= BP_BIN_HALF_RANGE)
        svlen_mask *= float(LEN_BIN_MIN <= abs(float(item.get("svlen", 0))) <= LEN_BIN_MAX)
        bp_residual_target = torch.from_numpy(
            raw_deltas - np.asarray([bin_to_bp(bp_bin_start), bin_to_bp(bp_bin_end)], dtype=np.float32)
        ).float()
        _len_center = max(1e-6, float(bin_to_len(len_bin)))
        _len_true = max(1e-6, abs(float(item.get("svlen", _len_center))))
        len_residual_target = torch.tensor(
            float(np.log(_len_true) - np.log(_len_center)), dtype=torch.float32
        )

        sample = {
            "image": torch.from_numpy(image_value).float(),
            "tokens": torch.from_numpy(tokens_value).float(),
            "seq": (
                _npz_or_zeros(arr, "seq", (SEQ_BREAKPOINTS, SEQ_CHANNELS, SEQ_LEN))
                if "seq" in arr
                else torch.zeros(SEQ_BREAKPOINTS, SEQ_CHANNELS, SEQ_LEN, dtype=torch.float32)
            ),
            "rule": _npz_or_zeros(arr, "rule", (RULE_DIM,)),
            "depth_profile": _npz_or_zeros(arr, "depth_profile", (DEPTH_BINS,)),
            "link": _npz_or_zeros(arr, "link", (LINK_NODES, LINK_FEATURES)),
            "assembly": _npz_or_zeros(arr, "assembly", (SEQ_BREAKPOINTS, SEQ_CHANNELS, SEQ_LEN)),
            "coverage_features": torch.from_numpy(coverage_features).float(),
            # sample weight from the frozen labeling protocol (positive 1.0 / negative 0.25 /
            # unknown 0.0). Defaults to 1.0 so older manifests keep their previous behaviour.
            "label_weight": torch.tensor(float(item.get("label_weight", 1.0)), dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
            "delta_breakpoints": torch.from_numpy(
                normalize_delta_breakpoints(item["delta_breakpoints"], self.target_config)
            ).float(),
            "svlen": torch.tensor(
                normalize_svlen_target(item["svlen"], self.target_config),
                dtype=torch.float32,
            ),
            "gt_label": torch.tensor(GT_TO_IDX.get(gt_label, GT_TO_IDX["UNK"]), dtype=torch.long),
            "af_label": torch.tensor(float(item.get("af_label", 0.0)), dtype=torch.float32),
            "fine_mask": torch.tensor(fine_mask, dtype=torch.float32),
            "presence_mask": torch.tensor(presence_mask, dtype=torch.float32),
            "group_mask": torch.tensor(group_mask, dtype=torch.float32),
            "type_mask": torch.tensor(fine_mask, dtype=torch.float32),
            "bbox_mask": torch.tensor(bbox_mask, dtype=torch.float32),
            "bp_mask": torch.tensor(bp_mask, dtype=torch.float32),
            "bp_start_mask": torch.tensor(bp_start_mask, dtype=torch.float32),
            "bp_end_mask": torch.tensor(bp_end_mask, dtype=torch.float32),
            "svlen_mask": torch.tensor(svlen_mask, dtype=torch.float32),
            "gt_mask": torch.tensor(gt_mask, dtype=torch.float32),
            "af_mask": torch.tensor(af_mask, dtype=torch.float32),
            "bp_bin_start": torch.tensor(bp_bin_start, dtype=torch.long),
            "bp_bin_end": torch.tensor(bp_bin_end, dtype=torch.long),
            "len_bin": torch.tensor(len_bin, dtype=torch.long),
            "bp_residual_target": bp_residual_target,
            "len_residual_target": len_residual_target,
            "orientation_label": torch.tensor(int(item.get("orientation_label", 0)), dtype=torch.long),
            "orientation_mask": torch.tensor(float(item.get("orientation_mask", 0.0)), dtype=torch.float32),
            "mate_valid_label": torch.tensor(int(item.get("mate_valid_label", 0)), dtype=torch.long),
            "mate_valid_mask": torch.tensor(float(item.get("mate_valid_mask", 0.0)), dtype=torch.float32),
            "meta": {
                "chrom": item["chrom"],
                "candidate_start": int(item["candidate_start"]),
                "candidate_end": int(item["candidate_end"]),
                # Raw PHYSICAL truth geometry, in bp. `batch["delta_breakpoints"]` and
                # `batch["svlen"]` are normalised for the regression heads (÷scale, log1p),
                # so any validation logic that needs real bp must read it from here — using
                # the normalised tensors silently flattened breakpoints to 0 and made every
                # length comparison fail.
                "truth_deltas": [float(x) for x in item.get("delta_breakpoints", [0.0, 0.0])],
                "truth_svlen": abs(float(item.get("svlen", 0.0))),
                "region_start": int(item["region_start"]),
                "region_end": int(item["region_end"]),
                "candidate_score": float(item.get("candidate_score", 0.0)),
                "candidate_support": float(item.get("candidate_support", 0.0)),
                "depth_mean": float(item.get("depth_mean", 1.0)),
                "depth_shift": float(item.get("depth_shift", 0.0)),
                "mapq_mean": float(item.get("mapq_mean", 0.0)),
                "strand_imbalance": float(item.get("strand_imbalance", 0.0)),
                "pattern_consistency_score": float(item.get("pattern_consistency_score", 0.0)),
                "complex_read_ratio": float(item.get("complex_read_ratio", 0.0)),
                "orientation_flip_support": float(item.get("orientation_flip_support", 0.0)),
                "breakpoint_compactness": float(item.get("breakpoint_compactness", 0.0)),
                "structure_consistency_score": float(item.get("structure_consistency_score", 0.0)),
                "structure_support_reads": float(item.get("structure_support_reads", 0.0)),
                "dominant_local_pattern": item.get("dominant_local_pattern", "none"),
                "proposal_id": item.get("proposal_id"),
                "svtype_prior": item.get("svtype_prior", "UNK"),
                "proposal_confidence": float(item.get("proposal_confidence", 0.0)),
                "proposal_uncertainty": float(item.get("proposal_uncertainty", 1.0)),
                "support_fraction": float(item.get("support_fraction", 0.0)),
                "clip_count": float(item.get("clip_count", 0.0)),
                "split_count": float(item.get("split_count", 0.0)),
                "indel_count": float(item.get("indel_count", 0.0)),
                "orientation_pattern": item.get("orientation_pattern", "."),
                "mate_chrom": item.get("mate_chrom"),
                "mate_pos": item.get("mate_pos"),
                "mate_orientation": item.get("mate_orientation"),
                "truth_mate_chrom": item.get("truth_mate_chrom"),
                "truth_mate_pos": item.get("truth_mate_pos"),
                "evidence_sources": item.get("evidence_sources", []),
                "gt_label": item.get("gt_label", "UNK"),
                "af_label": float(item.get("af_label", 0.0)),
                "repeat_flag": float(item.get("repeat_flag", 0.0)),
                "repeat_content": float(item.get("repeat_content", 0.0)),
                "hard_negative_score": float(item.get("hard_negative_score", 0.0)),
                "sample_id": item.get("sample_id", "sample"),
                "dataset_name": item.get("dataset_name", "default"),
                "truth_strength": item.get("truth_strength", "strong"),
                "supervision_source": item.get("supervision_source", "none"),
                "label_source": item.get("label_source", item.get("supervision_source", "none")),
                "matched_svtype": item.get("matched_svtype", "NONE"),
                "matched_id": item.get("matched_id", "."),
                "is_pseudo_label": float(item.get("is_pseudo_label", 0.0)),
                "is_simulated_label": float(item.get("is_simulated_label", 0.0)),
                "is_extended_background": float(item.get("is_extended_background", 0.0)),
                "platform": item.get("platform", "unknown"),
                "coverage": float(item.get("coverage", 0.0)),
                "full_coverage": float(item.get("full_coverage", 0.0)),
                "normalized_coverage": float(item.get("normalized_coverage", 0.0)),
                "is_downsampled": float(item.get("is_downsampled", 0.0)),
                "split_group": item.get("split_group", item.get("sample_id", "sample")),
            },
        }
        return sample


def candidate_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    images = torch.stack([x["image"] for x in batch], dim=0)
    tokens = torch.stack([x["tokens"] for x in batch], dim=0)
    seq = torch.stack([x["seq"] for x in batch], dim=0)
    rule = torch.stack([x["rule"] for x in batch], dim=0)
    depth_profile = torch.stack([x["depth_profile"] for x in batch], dim=0)
    link = torch.stack([x["link"] for x in batch], dim=0)
    assembly = torch.stack([x["assembly"] for x in batch], dim=0)
    coverage_features = torch.stack([x["coverage_features"] for x in batch], dim=0)
    label_weights = torch.stack([x["label_weight"] for x in batch], dim=0)
    labels = torch.stack([x["label"] for x in batch], dim=0)
    deltas = torch.stack([x["delta_breakpoints"] for x in batch], dim=0)
    svlen = torch.stack([x["svlen"] for x in batch], dim=0)
    af_label = torch.stack([x["af_label"] for x in batch], dim=0)
    gt_label = torch.stack([x["gt_label"] for x in batch], dim=0)
    fine_mask = torch.stack([x["fine_mask"] for x in batch], dim=0)
    presence_mask = torch.stack([x["presence_mask"] for x in batch], dim=0)
    group_mask = torch.stack([x["group_mask"] for x in batch], dim=0)
    type_mask = torch.stack([x["type_mask"] for x in batch], dim=0)
    bbox_mask = torch.stack([x["bbox_mask"] for x in batch], dim=0)
    bp_mask = torch.stack([x["bp_mask"] for x in batch], dim=0)
    bp_start_mask = torch.stack([x["bp_start_mask"] for x in batch], dim=0)
    bp_end_mask = torch.stack([x["bp_end_mask"] for x in batch], dim=0)
    svlen_mask = torch.stack([x["svlen_mask"] for x in batch], dim=0)
    gt_mask = torch.stack([x["gt_mask"] for x in batch], dim=0)
    af_mask = torch.stack([x["af_mask"] for x in batch], dim=0)
    bp_bin_start = torch.stack([x["bp_bin_start"] for x in batch], dim=0)
    bp_bin_end = torch.stack([x["bp_bin_end"] for x in batch], dim=0)
    len_bin = torch.stack([x["len_bin"] for x in batch], dim=0)
    bp_residual_target = torch.stack([x["bp_residual_target"] for x in batch], dim=0)
    len_residual_target = torch.stack([x["len_residual_target"] for x in batch], dim=0)
    orientation_label = torch.stack([x["orientation_label"] for x in batch], dim=0)
    orientation_mask = torch.stack([x["orientation_mask"] for x in batch], dim=0)
    mate_valid_label = torch.stack([x["mate_valid_label"] for x in batch], dim=0)
    mate_valid_mask = torch.stack([x["mate_valid_mask"] for x in batch], dim=0)
    meta = [x["meta"] for x in batch]

    return {
        "image": images,
        "tokens": tokens,
        "seq": seq,
        "rule": rule,
        "depth_profile": depth_profile,
        "link": link,
        "assembly": assembly,
        "coverage_features": coverage_features,
        "label_weight": label_weights,
        "label": labels,
        "delta_breakpoints": deltas,
        "svlen": svlen,
        "af_label": af_label,
        "gt_label": gt_label,
        "fine_mask": fine_mask,
        "presence_mask": presence_mask,
        "group_mask": group_mask,
        "type_mask": type_mask,
        "bbox_mask": bbox_mask,
        "bp_mask": bp_mask,
        "bp_start_mask": bp_start_mask,
        "bp_end_mask": bp_end_mask,
        "svlen_mask": svlen_mask,
        "gt_mask": gt_mask,
        "af_mask": af_mask,
        "bp_bin_start": bp_bin_start,
        "bp_bin_end": bp_bin_end,
        "len_bin": len_bin,
        "bp_residual_target": bp_residual_target,
        "len_residual_target": len_residual_target,
        "orientation_label": orientation_label,
        "orientation_mask": orientation_mask,
        "mate_valid_label": mate_valid_label,
        "mate_valid_mask": mate_valid_mask,
        "meta": meta,
    }


def load_manifest(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def split_manifest(manifest_path: str, out_dir: str, val_ratio: float = 0.1, seed: int = 42) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    items = load_manifest(manifest_path)
    split_keys = [item.get("split_group") or item.get("sample_id") or f"item_{i}" for i, item in enumerate(items)]

    if len(set(split_keys)) >= 2:
        groups: dict[str, list[int]] = {}
        for i, key in enumerate(split_keys):
            groups.setdefault(str(key), []).append(i)

        group_keys = np.asarray(list(groups.keys()), dtype=object)
        rng.shuffle(group_keys)
        n_val_groups = int(round(len(group_keys) * val_ratio))
        n_val_groups = min(len(group_keys) - 1, max(1, n_val_groups))
        val_group_keys = set(group_keys[:n_val_groups].tolist())
        val_idx = {idx for key in val_group_keys for idx in groups[key]}
    else:
        idx = np.arange(len(items))
        rng.shuffle(idx)
        n_val = max(1, int(len(items) * val_ratio))
        val_idx = set(idx[:n_val].tolist())

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train_manifest.jsonl"
    val_path = out / "val_manifest.jsonl"

    with open(train_path, "w", encoding="utf-8") as f_train, open(val_path, "w", encoding="utf-8") as f_val:
        for i, item in enumerate(items):
            target = f_val if i in val_idx else f_train
            target.write(json.dumps(item, ensure_ascii=False) + "\n")

    return str(train_path), str(val_path)
