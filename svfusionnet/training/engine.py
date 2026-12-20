from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from svfusionnet.constants import GT_TO_IDX, PRESENCE_TO_IDX, fine_index_to_group_index, fine_index_to_presence_index
from svfusionnet.utils.metrics import classification_report, per_class_report

from .losses import multitask_loss


def _to_device(batch: Dict, device: torch.device) -> Dict:
    return {
        "image": batch["image"].to(device),
        "tokens": batch["tokens"].to(device),
        "seq": batch["seq"].to(device) if "seq" in batch else None,
        "rule": batch["rule"].to(device) if "rule" in batch else None,
        "depth_profile": batch["depth_profile"].to(device) if "depth_profile" in batch else None,
        "link": batch["link"].to(device) if "link" in batch else None,
        "assembly": batch["assembly"].to(device) if "assembly" in batch else None,
        "label_weight": batch["label_weight"].to(device) if "label_weight" in batch else None,
        "coverage_features": batch["coverage_features"].to(device),
        "label": batch["label"].to(device),
        "delta_breakpoints": batch["delta_breakpoints"].to(device),
        "svlen": batch["svlen"].to(device),
        "gt_label": batch["gt_label"].to(device),
        "af_label": batch["af_label"].to(device),
        "fine_mask": batch["fine_mask"].to(device),
        "presence_mask": batch["presence_mask"].to(device),
        "group_mask": batch["group_mask"].to(device),
        "type_mask": batch["type_mask"].to(device),
        "bbox_mask": batch["bbox_mask"].to(device),
        "bp_mask": batch.get("bp_mask", batch["bbox_mask"]).to(device),
        "bp_start_mask": batch.get("bp_start_mask", batch.get("bp_mask", batch["bbox_mask"])).to(device),
        "bp_end_mask": batch.get("bp_end_mask", batch.get("bp_mask", batch["bbox_mask"])).to(device),
        "svlen_mask": batch.get("svlen_mask", batch["bbox_mask"]).to(device),
        "gt_mask": batch["gt_mask"].to(device),
        "af_mask": batch["af_mask"].to(device),
        "bp_bin_start": batch["bp_bin_start"].to(device),
        "bp_bin_end": batch["bp_bin_end"].to(device),
        "len_bin": batch["len_bin"].to(device),
        "bp_residual_target": batch["bp_residual_target"].to(device) if "bp_residual_target" in batch else None,
        "len_residual_target": batch["len_residual_target"].to(device) if "len_residual_target" in batch else None,
        "orientation_label": batch["orientation_label"].to(device) if "orientation_label" in batch else None,
        "orientation_mask": batch["orientation_mask"].to(device) if "orientation_mask" in batch else None,
        "mate_valid_label": batch["mate_valid_label"].to(device) if "mate_valid_label" in batch else None,
        "mate_valid_mask": batch["mate_valid_mask"].to(device) if "mate_valid_mask" in batch else None,
        "meta": batch["meta"],
    }


def _masked_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.size == 0:
        return 0.0
    return float((pred == target).mean())


def _presence_targets(labels: np.ndarray) -> np.ndarray:
    return np.asarray([fine_index_to_presence_index(int(x)) for x in labels], dtype=np.int64)


def _group_targets(labels: np.ndarray) -> np.ndarray:
    return np.asarray([fine_index_to_group_index(int(x)) for x in labels], dtype=np.int64)


def run_training(
    model,
    loader,
    optimizer,
    device,
    none_label_idx,
    loss_weights,
    fine_loss_type="ce",
    fine_class_weights=None,
    presence_class_weights=None,
    focal_gamma=2.0,
    grad_clip_norm=None,
    scaler=None,
):
    model.train()
    meter = {
        "loss": 0.0,
        "loss_fine": 0.0,
        "loss_presence": 0.0,
        "loss_group": 0.0,
        "loss_bp": 0.0,
        "loss_len": 0.0,
        "loss_gt": 0.0,
        "loss_af": 0.0,
        "loss_bp_bin": 0.0,
        "loss_len_bin": 0.0,
    }
    n_steps = 0
    use_amp = scaler is not None

    class_weights = fine_class_weights.to(device) if fine_class_weights is not None else None
    pres_class_weights = presence_class_weights.to(device) if presence_class_weights is not None else None

    for batch in loader:
        batch = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(
                batch["image"],
                batch["tokens"],
                coverage_features=batch["coverage_features"],
                seq=batch.get("seq"),
                rule=batch.get("rule"),
                depth=batch.get("depth_profile"),
                link=batch.get("link"),
                assembly=batch.get("assembly"),
            )
            loss, metrics = multitask_loss(
                outputs,
                batch,
                none_label_idx=none_label_idx,
                w_fine=loss_weights["fine"],
                w_presence=loss_weights["presence"],
                w_group=loss_weights.get("group", 0.0),
                w_bp=loss_weights.get("bp", 1.0),
                w_len=loss_weights.get("len", 0.5),
                w_gt=loss_weights.get("gt", 0.0),
                w_af=loss_weights.get("af", 0.0),
                w_bp_bin=loss_weights.get("bp_bin", 2.0),
                w_len_bin=loss_weights.get("len_bin", 1.0),
                # Structure-head weights must be forwarded too, otherwise editing them in
                # the config silently does nothing and the defaults always apply.
                w_bp_res=loss_weights.get("bp_res", 0.5),
                w_len_res=loss_weights.get("len_res", 0.25),
                w_orient=loss_weights.get("orient", 0.3),
                w_mate=loss_weights.get("mate", 0.3),
                fine_loss_type=fine_loss_type,
                fine_class_weights=class_weights,
                presence_class_weights=pres_class_weights,
                focal_gamma=focal_gamma,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss detected: {float(loss.detach().cpu())}")

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
            optimizer.step()

        for k in meter:
            if k in metrics:
                meter[k] += metrics[k]
        n_steps += 1

    for k in meter:
        meter[k] /= max(1, n_steps)
    return meter


@torch.no_grad()
def run_validation(model, loader, device, none_label_idx, loss_weights, fine_loss_type="ce", fine_class_weights=None, presence_class_weights=None, focal_gamma=2.0, use_amp=False):
    model.eval()
    meter = {
        "loss": 0.0,
        "loss_fine": 0.0,
        "loss_presence": 0.0,
        "loss_group": 0.0,
        "loss_bp": 0.0,
        "loss_len": 0.0,
        "loss_gt": 0.0,
        "loss_af": 0.0,
        "loss_bp_bin": 0.0,
        "loss_len_bin": 0.0,
    }
    n_steps = 0

    all_true = []
    all_pred = []
    all_pred_ungated = []
    all_presence_true = []
    all_presence_pred = []
    all_group_true = []
    all_group_pred = []
    all_gt_true = []
    all_gt_pred = []
    all_af_true = []
    all_af_pred = []
    all_bp_bin: list = []
    all_len_bin: list = []
    all_meta_list: list = []

    class_weights = fine_class_weights.to(device) if fine_class_weights is not None else None
    pres_class_weights = presence_class_weights.to(device) if presence_class_weights is not None else None

    for batch in loader:
        batch = _to_device(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(
                batch["image"],
                batch["tokens"],
                coverage_features=batch["coverage_features"],
                seq=batch.get("seq"),
                rule=batch.get("rule"),
                depth=batch.get("depth_profile"),
                link=batch.get("link"),
                assembly=batch.get("assembly"),
            )
            _, metrics = multitask_loss(
                outputs,
                batch,
                none_label_idx=none_label_idx,
                w_fine=loss_weights["fine"],
                w_presence=loss_weights["presence"],
                w_group=loss_weights.get("group", 0.0),
                w_bp=loss_weights.get("bp", 1.0),
                w_len=loss_weights.get("len", 0.5),
                w_gt=loss_weights.get("gt", 0.0),
                w_af=loss_weights.get("af", 0.0),
                w_bp_bin=loss_weights.get("bp_bin", 2.0),
                w_len_bin=loss_weights.get("len_bin", 1.0),
                # Structure-head weights must be forwarded too, otherwise editing them in
                # the config silently does nothing and the defaults always apply.
                w_bp_res=loss_weights.get("bp_res", 0.5),
                w_len_res=loss_weights.get("len_res", 0.25),
                w_orient=loss_weights.get("orient", 0.3),
                w_mate=loss_weights.get("mate", 0.3),
                fine_loss_type=fine_loss_type,
                fine_class_weights=class_weights,
                presence_class_weights=pres_class_weights,
                focal_gamma=focal_gamma,
            )
        for k in meter:
            if k in metrics:
                meter[k] += metrics[k]
        n_steps += 1

        fine_pred = outputs.get("fine_logits", outputs["logits"]).argmax(dim=-1).float().cpu().numpy()
        # presence/group heads were merged into the 6-class head (NONE is class 6), so those
        # two views are DERIVED from the single prediction rather than read from their own
        # heads. This removes the old conflict where presence could veto a confident fine
        # prediction; the type head is now the single authority.
        from svfusionnet.constants import fine_index_to_group_index, fine_index_to_presence_index

        presence_pred = np.array(
            [fine_index_to_presence_index(int(v)) for v in fine_pred], dtype=np.float32
        )
        group_pred = np.array([fine_index_to_group_index(int(v)) for v in fine_pred], dtype=np.float32)
        gated_pred = fine_pred.copy()

        labels = batch["label"].float().cpu().numpy()
        # Metrics must use the same eligibility contract as the loss. In particular,
        # unknown rows have label_weight=0 and must not influence validation, threshold
        # selection, or early stopping even if an old mask field is non-zero.
        eligible = batch["label_weight"].float().cpu().numpy() > 0

        presence_keep = eligible & (batch["fine_mask"].float().cpu().numpy() > 0)
        if presence_keep.any():
            all_true.append(labels[presence_keep])
            all_pred.append(gated_pred[presence_keep])
            all_pred_ungated.append(fine_pred[presence_keep])
            bp_bin = outputs.get("bp_bin_logits")
            len_bin = outputs.get("len_bin_logits")
            if bp_bin is not None:
                all_bp_bin.append(bp_bin.float().cpu().numpy()[presence_keep])
            if len_bin is not None:
                all_len_bin.append(len_bin.float().cpu().numpy()[presence_keep])
            all_meta_list.append([batch["meta"][j] for j in range(len(batch["meta"]))
                                  if presence_keep[j]])
            presence_true = _presence_targets(labels[presence_keep])
            all_presence_true.append(presence_true)
            all_presence_pred.append(presence_pred[presence_keep])

        group_keep = eligible & (batch["group_mask"].float().cpu().numpy() > 0)
        if group_keep.any():
            group_true = _group_targets(labels[group_keep])
            all_group_true.append(group_true)
            all_group_pred.append(group_pred[group_keep])


    for k in meter:
        meter[k] /= max(1, n_steps)

    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.int64)
    report = classification_report(y_true=y_true, y_pred=y_pred, none_idx=none_label_idx)
    meter.update({f"val_{k}": v for k, v in report.items()})
    per_cls = per_class_report(y_true=y_true, y_pred=y_pred, none_idx=none_label_idx)
    meter.update(per_cls)
    f1s = [v for k, v in per_cls.items() if k.startswith("val_f1_")]
    meter["val_macro_f1"] = sum(f1s) / max(1, len(f1s)) if f1s else 0.0

    if all_pred_ungated:
        y_pred_ug = np.concatenate(all_pred_ungated) if all_pred_ungated else np.array([], dtype=np.int64)
        ug_report = classification_report(y_true=y_true, y_pred=y_pred_ug, none_idx=none_label_idx)
        meter["val_f1_ungated"] = ug_report["f1"]
        meter["val_precision_ungated"] = ug_report["precision"]
        meter["val_recall_ungated"] = ug_report["recall"]
        meter["val_tp_ungated"] = ug_report["tp"]
    else:
        meter["val_f1_ungated"] = 0.0
        meter["val_precision_ungated"] = 0.0
        meter["val_recall_ungated"] = 0.0
        meter["val_tp_ungated"] = 0

    from svfusionnet.constants import BP_BIN_COUNT, IDX_TO_LABEL, LEN_BIN_COUNT, bin_to_bp, bin_to_len
    from svfusionnet.constants import LABEL_TO_IDX as _L2I

    _all_truvari_tp = []
    _all_truvari_fp = []
    _all_truvari_fn = []

    if all_pred_ungated and all_bp_bin:
        _y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.int64)
        _y_pred_ug = np.concatenate(all_pred_ungated) if all_pred_ungated else np.array([], dtype=np.int64)
        _bp_bin_all = np.concatenate(all_bp_bin, axis=0)
        _len_bin_all = np.concatenate(all_len_bin, axis=0)
        _meta_all = [m for batch_meta in all_meta_list for m in batch_meta]

        none_idx = _L2I["NONE"]
        refdist = 500
        pctsize = 0.3

        for n in range(len(_y_true)):
            truth_label = int(_y_true[n])
            pred_label = int(_y_pred_ug[n])
            truth_is_sv = truth_label != none_idx
            pred_is_sv = pred_label != none_idx

            if not truth_is_sv and not pred_is_sv:
                continue  # true negative, skip

            meta = _meta_all[n]
            truth_start = int(meta.get("candidate_start", 0))
            truth_end = int(meta.get("candidate_end", 0))
            # `candidate_start/end` is the CANDIDATE WINDOW, not the truth SV. Using it as
            # the truth geometry made the breakpoint test tautological (|pred - cand| is
            # exactly |delta|, which bin_to_bp bounds at +-490 < refdist=500, so it always
            # passed) and made the INS size test compare a real insertion length against a
            # ~100 bp window. The true geometry travels in the batch as the regression
            # targets; use those instead.
            # Raw PHYSICAL truth geometry from meta (bp). Note: batch["delta_breakpoints"]
            # and batch["svlen"] are NORMALISED for the regression heads (divided by
            # delta_breakpoint_scale, log1p-transformed), so using them here would round
            # breakpoints to 0 and make every length ratio meaningless.
            truth_deltas = meta.get("truth_deltas", [0.0, 0.0])
            truth_start_real = truth_start + int(round(float(truth_deltas[0])))
            truth_end_real = truth_end + int(round(float(truth_deltas[1])))
            real_svlen = float(meta.get("truth_svlen", 0.0))
            matched_svtype = meta.get("matched_svtype", "NONE")

            # Decode predicted breakpoints
            bp_bin = _bp_bin_all[n]
            pred_start_bin = bp_bin[:BP_BIN_COUNT].argmax()
            pred_end_bin = bp_bin[BP_BIN_COUNT:].argmax()
            pred_delta_start = bin_to_bp(int(pred_start_bin))
            pred_delta_end = bin_to_bp(int(pred_end_bin))
            pred_start = truth_start + int(pred_delta_start)
            pred_end = truth_end + int(pred_delta_end)

            # Decode predicted length
            len_bin_idx = int(_len_bin_all[n].argmax())
            pred_svlen = bin_to_len(len_bin_idx)

            pred_svtype = IDX_TO_LABEL[int(pred_label)] if pred_is_sv else "NONE"

            if truth_is_sv and pred_is_sv:
                # Truvari-style match against the REAL truth geometry.
                match_start_ok = abs(pred_start - truth_start_real) <= refdist
                if pred_svtype == "INS":
                    match_end_ok = True  # point event: no second endpoint to compare
                    size_ok = abs(pred_svlen - real_svlen) / max(1.0, real_svlen) <= pctsize
                elif pred_svtype == "BND":
                    match_end_ok = True
                    size_ok = True       # breakends carry no determinate length
                else:
                    match_end_ok = abs(pred_end - truth_end_real) <= refdist
                    truth_len = real_svlen if real_svlen > 0 else max(1.0, abs(truth_end_real - truth_start_real))
                    size_ok = abs(pred_svlen - truth_len) / max(1.0, truth_len) <= pctsize
                type_ok = (matched_svtype == "NONE" or pred_svtype == matched_svtype
                           or pred_svtype == IDX_TO_LABEL.get(truth_label, "NONE"))

                if match_start_ok and match_end_ok and size_ok and type_ok:
                    _all_truvari_tp.append(1)
                    _all_truvari_fp.append(0)
                    _all_truvari_fn.append(0)
                else:
                    _all_truvari_tp.append(0)
                    _all_truvari_fp.append(1)
                    _all_truvari_fn.append(1)
            elif pred_is_sv and not truth_is_sv:
                _all_truvari_tp.append(0)
                _all_truvari_fp.append(1)
                _all_truvari_fn.append(0)
            elif truth_is_sv and not pred_is_sv:
                _all_truvari_tp.append(0)
                _all_truvari_fp.append(0)
                _all_truvari_fn.append(1)

    if _all_truvari_tp:
        tp = sum(_all_truvari_tp)
        fp = sum(_all_truvari_fp)
        fn = sum(_all_truvari_fn)
        meter["val_truvari_precision"] = tp / max(1, tp + fp)
        meter["val_truvari_recall"] = tp / max(1, tp + fn)
        meter["val_truvari_f1"] = (2 * meter["val_truvari_precision"] * meter["val_truvari_recall"]
                                    / max(1e-8, meter["val_truvari_precision"] + meter["val_truvari_recall"]))
        meter["val_truvari_tp"] = tp
        meter["val_truvari_fp"] = fp
        meter["val_truvari_fn"] = fn
    else:
        meter["val_truvari_f1"] = 0.0
        meter["val_truvari_precision"] = 0.0
        meter["val_truvari_recall"] = 0.0
        meter["val_truvari_tp"] = 0
        meter["val_truvari_fp"] = 0
        meter["val_truvari_fn"] = 0

    if all_presence_true:
        presence_true = np.concatenate(all_presence_true)
        presence_pred = np.concatenate(all_presence_pred)
        meter["val_presence_acc"] = _masked_accuracy(presence_pred, presence_true)
        # SV recall: fraction of true SVs that presence predicts as SV
        sv_mask = presence_true == 1
        if sv_mask.any():
            meter["val_presence_sv_recall"] = float((presence_pred[sv_mask] == 1).mean())
            sv_pred_mask = presence_pred == 1
            meter["val_presence_sv_precision"] = float((presence_true[sv_pred_mask] == 1).mean()) if sv_pred_mask.any() else 0.0
        else:
            meter["val_presence_sv_recall"] = 0.0
            meter["val_presence_sv_precision"] = 0.0
    else:
        meter["val_presence_acc"] = 0.0
        meter["val_presence_sv_recall"] = 0.0
        meter["val_presence_sv_precision"] = 0.0

    if all_group_true:
        group_true = np.concatenate(all_group_true)
        group_pred = np.concatenate(all_group_pred)
        meter["val_group_acc"] = _masked_accuracy(group_pred, group_true)
    else:
        meter["val_group_acc"] = 0.0

    if all_gt_true:
        gt_true = np.concatenate(all_gt_true)
        gt_pred = np.concatenate(all_gt_pred)
        valid = gt_true != GT_TO_IDX["UNK"]
        meter["val_gt_acc"] = float((gt_true[valid] == gt_pred[valid]).mean()) if valid.any() else 0.0
    else:
        meter["val_gt_acc"] = 0.0

    if all_af_true:
        af_true = np.concatenate(all_af_true)
        af_pred = np.concatenate(all_af_pred)
        meter["val_af_mae"] = float(np.mean(np.abs(af_true - af_pred)))
    else:
        meter["val_af_mae"] = 0.0
    return meter
