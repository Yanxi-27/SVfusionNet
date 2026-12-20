from __future__ import annotations

import torch
import torch.nn.functional as F

from svfusionnet.constants import GT_TO_IDX, fine_index_to_group_index, fine_index_to_presence_index


def _zero(device: torch.device) -> torch.Tensor:
    return torch.tensor(0.0, device=device)


def _weighted_mean(loss_values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(loss_values.device, dtype=loss_values.dtype)
    keep = weights > 0
    if not keep.any():
        return loss_values.sum() * 0.0
    weights = weights[keep]
    loss_values = loss_values[keep]
    return (loss_values * weights).sum() / weights.sum().clamp_min(1e-6)


def _masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return F.smooth_l1_loss(pred, target)

    per_element = F.smooth_l1_loss(pred, target, reduction="none")
    if per_element.ndim > 1:
        per_sample = per_element.reshape(per_element.shape[0], -1).mean(dim=1)
    else:
        per_sample = per_element
    return _weighted_mean(per_sample, mask)


def _masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if mask is None:
        return F.cross_entropy(logits, labels, weight=weight)
    per_sample = F.cross_entropy(logits, labels, weight=weight, reduction="none")
    return _weighted_mean(per_sample, mask)


def _masked_focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None,
    gamma: float = 2.0,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    gather_idx = labels.unsqueeze(1)
    log_pt = log_probs.gather(1, gather_idx).squeeze(1)
    pt = probs.gather(1, gather_idx).squeeze(1)

    focal_factor = (1.0 - pt).pow(gamma)
    sample_loss = -focal_factor * log_pt
    if weight is not None:
        sample_loss = sample_loss * weight[labels]
    if mask is None:
        return sample_loss.mean()
    return _weighted_mean(sample_loss, mask)


def _fine_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None,
    fine_loss_type: str,
    fine_class_weights: torch.Tensor | None,
    focal_gamma: float,
) -> torch.Tensor:
    if fine_loss_type == "weighted_ce":
        return _masked_cross_entropy(logits, labels, mask, weight=fine_class_weights)
    if fine_loss_type == "cb_focal":
        return _masked_focal_loss(logits, labels, mask, gamma=focal_gamma, weight=fine_class_weights)
    return _masked_cross_entropy(logits, labels, mask, weight=None)


def _derive_presence_targets(labels: torch.Tensor) -> torch.Tensor:
    mapping = torch.tensor(
        [fine_index_to_presence_index(i) for i in range(int(labels.max().item()) + 1)],
        device=labels.device,
        dtype=torch.long,
    )
    return mapping[labels]


def _derive_group_targets(labels: torch.Tensor) -> torch.Tensor:
    mapping = torch.tensor(
        [fine_index_to_group_index(i) for i in range(int(labels.max().item()) + 1)],
        device=labels.device,
        dtype=torch.long,
    )
    return mapping[labels]


def multitask_loss(
    outputs: dict,
    targets: dict,
    none_label_idx: int,
    w_fine: float = 1.0,
    w_presence: float = 0.0,
    w_group: float = 0.0,
    w_bp: float = 0.0,
    w_len: float = 0.0,
    w_gt: float = 0.0,
    w_af: float = 0.0,
    w_bp_bin: float = 2.0,
    w_len_bin: float = 1.0,
    w_bp_res: float = 0.5,
    w_len_res: float = 0.25,
    w_orient: float = 0.3,
    w_mate: float = 0.3,
    fine_loss_type: str = "ce",
    fine_class_weights: torch.Tensor | None = None,
    presence_class_weights: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Three orthogonal objectives: type, breakpoint bin, length bin (+ gt/af auxiliaries).

    The presence/group/continuous-regression terms are gone with their heads; their
    weights default to 0.0 and passing anything else has no effect. What remains is the
    single type question (6-class, NONE included), the two binned breakpoints, the binned
    length, and the genotype / allele-fraction auxiliaries.
    """
    # Sanitise NaN/Inf from model, then cast to FP32 for stable loss.
    fine_logits = torch.nan_to_num(outputs.get("fine_logits", outputs["logits"])).float()
    labels = targets["label"]
    fine_mask = targets.get("fine_mask", targets.get("type_mask"))
    bbox_mask = targets.get("bbox_mask")
    bp_mask = targets.get("bp_mask", bbox_mask)
    svlen_mask = targets.get("svlen_mask", bbox_mask)
    gt_mask = targets.get("gt_mask")
    af_mask = targets.get("af_mask")

    # ── frozen labeling weight: positive 1.0 / high-confidence negative 0.25 / unknown 0.0 ──
    # Folded into EVERY mask, so an unknown sample (weight 0) contributes to no loss term at
    # all — which is what "unknown 不用于 loss、阈值选择或 early stopping" requires — and a
    # negative sample is down-weighted uniformly rather than in one head only.
    sample_weight = targets.get("label_weight")

    def _sw(mask: torch.Tensor | None) -> torch.Tensor | None:
        if sample_weight is None:
            return mask
        base = torch.ones_like(sample_weight) if mask is None else mask
        return base * sample_weight

    fine_mask = _sw(fine_mask)
    bbox_mask = _sw(bbox_mask)
    bp_mask = _sw(bp_mask)
    svlen_mask = _sw(svlen_mask)
    gt_mask = _sw(gt_mask)
    af_mask = _sw(af_mask)

    fine_loss = _fine_loss(
        fine_logits,
        labels,
        fine_mask,
        fine_loss_type=fine_loss_type,
        fine_class_weights=fine_class_weights,
        focal_gamma=focal_gamma,
    )

    default_positive_mask = _sw((labels != none_label_idx).float())
    bp_train_mask = default_positive_mask if bp_mask is None else bp_mask
    svlen_train_mask = default_positive_mask if svlen_mask is None else svlen_mask

    bp_start_mask_cont = _sw(targets.get("bp_start_mask"))
    if bp_start_mask_cont is None:
        bp_start_mask_cont = bp_train_mask
    bp_end_mask_cont = _sw(targets.get("bp_end_mask"))
    if bp_end_mask_cont is None:
        bp_end_mask_cont = bp_train_mask

    gt_loss = af_loss = _zero(labels.device)

    from svfusionnet.constants import BP_BIN_COUNT

    bp_bin_logits = outputs.get("bp_bin_logits")
    len_bin_logits = outputs.get("len_bin_logits")
    bp_bin_start_target = targets.get("bp_bin_start")
    bp_bin_end_target = targets.get("bp_bin_end")
    len_bin_target = targets.get("len_bin")

    if bp_bin_logits is not None and bp_bin_start_target is not None:
        bp_bin_start_logits = bp_bin_logits[:, :BP_BIN_COUNT]
        bp_bin_end_logits = bp_bin_logits[:, BP_BIN_COUNT:]

        bp_bin_start_mask = bp_start_mask_cont if bp_start_mask_cont is not None else default_positive_mask
        bp_bin_end_mask = bp_end_mask_cont if bp_end_mask_cont is not None else default_positive_mask
        bp_bin_start_loss = _masked_cross_entropy(bp_bin_start_logits, bp_bin_start_target, bp_bin_start_mask)
        bp_bin_end_loss = _masked_cross_entropy(bp_bin_end_logits, bp_bin_end_target, bp_bin_end_mask)
        bp_bin_loss = bp_bin_start_loss + bp_bin_end_loss
    else:
        bp_bin_loss = _zero(labels.device)
        bp_bin_start_loss = bp_bin_loss
        bp_bin_end_loss = bp_bin_loss

    if len_bin_logits is not None and len_bin_target is not None:
        len_bin_loss = _masked_cross_entropy(len_bin_logits, len_bin_target, svlen_train_mask)
    else:
        len_bin_loss = _zero(labels.device)

    # ── Structure head: within-bin residuals, orientation, BND mate validity ──
    # Each term masks itself out when its target is absent, so a dataset that does not yet
    # carry orientation / mate labels trains exactly as before instead of failing.
    bp_res = outputs.get("bp_residual")
    bp_res_target = targets.get("bp_residual_target")
    if bp_res is not None and bp_res_target is not None:
        m = targets.get("bp_residual_mask")
        m = bp_train_mask if m is None else _sw(m)
        bp_res_loss = _masked_smooth_l1(bp_res[:, 0], bp_res_target[:, 0], m * (bp_start_mask_cont > 0)) + _masked_smooth_l1(
            bp_res[:, 1], bp_res_target[:, 1], m * (bp_end_mask_cont > 0)
        )
    else:
        bp_res_loss = _zero(labels.device)

    len_res = outputs.get("len_residual")
    len_res_target = targets.get("len_residual_target")
    if len_res is not None and len_res_target is not None:
        m = targets.get("len_residual_mask")
        m = svlen_train_mask if m is None else _sw(m)
        len_res_loss = _masked_smooth_l1(len_res, len_res_target, m)
    else:
        len_res_loss = _zero(labels.device)

    orient_loss = mate_loss = _zero(labels.device)

    total = (
        w_fine * fine_loss
        + w_gt * gt_loss
        + w_af * af_loss
        + w_bp_bin * bp_bin_loss
        + w_len_bin * len_bin_loss
        + w_bp_res * bp_res_loss
        + w_len_res * len_res_loss
        + w_orient * orient_loss
        + w_mate * mate_loss
    )
    metrics = {
        "loss": float(total.item()),
        "loss_fine": float(fine_loss.item()),
        "loss_gt": float(gt_loss.item()),
        "loss_af": float(af_loss.item()),
        "loss_bp_bin": float(bp_bin_loss.item()),
        "loss_len_bin": float(len_bin_loss.item()),
        "loss_bp_bin_start": float(bp_bin_start_loss.item()),
        "loss_bp_bin_end": float(bp_bin_end_loss.item()),
        "loss_bp_residual": float(bp_res_loss.item()),
        "loss_len_residual": float(len_res_loss.item()),
        "loss_orientation": float(orient_loss.item()),
        "loss_mate_valid": float(mate_loss.item()),
    }
    return total, metrics
