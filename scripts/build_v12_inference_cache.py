#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    wait,
)
from pathlib import Path

import numpy as np
import pysam

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svfusionnet.data.candidate_recall import Candidate
from svfusionnet.data.dataset import (
    COVERAGE_FEATURE_DIM,
    build_coverage_features,
)
from svfusionnet.data.feature_builder import (
    FeatureBuilder,
    FeatureConfig,
)
from svfusionnet.inference.local_refinement import (
    refine_from_exact_evidence,
)


_ALN = None
_FASTA = None
_BUILDER = None
_OUT = None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _valid(npz_path: Path, meta_path: Path):
    if not npz_path.is_file() or not meta_path.is_file():
        return False

    try:
        with np.load(npz_path) as z:
            if tuple(z["image"].shape) != (128, 22):
                return False
            if tuple(z["tokens"].shape) != (1024, 18):
                return False
            if tuple(z["coverage_features"].shape) != (
                COVERAGE_FEATURE_DIM,
            ):
                return False

        with meta_path.open(encoding="utf-8") as f:
            m = json.load(f)

        if "chrom" not in m:
            return False

        return True

    except Exception:
        return False


def _worker_init(bam, fasta, out_dir):
    global _ALN
    global _FASTA
    global _BUILDER
    global _OUT

    _ALN = pysam.AlignmentFile(
        bam,
        "rb",
    )

    _FASTA = pysam.FastaFile(
        fasta,
    )

    cfg = FeatureConfig(
        window_bp=2048,
        use_v7=True,
        max_reads=128,
        per_read_dim=22,
        pos_resolution=1024,
        per_pos_dim=18,
    )

    _BUILDER = FeatureBuilder(cfg)
    _OUT = Path(out_dir)


def _candidate_from_dict(d):
    return Candidate(
        chrom=str(d["chrom"]),
        start=int(d["start"]),
        end=int(d["end"]),
        score=float(d["score"]),
        evidence=dict(d["evidence"]),
        proposal_id=str(d.get("proposal_id", "")),
        svtype_prior=str(d.get("svtype_prior", "UNK")),
        orientation_pattern=str(
            d.get("orientation_pattern", ".")
        ),
        mate_chrom=d.get("mate_chrom"),
        mate_pos=d.get("mate_pos"),
        mate_orientation=d.get("mate_orientation"),
        complex_event=bool(
            d.get("complex_event", False)
        ),
        needs_assembly=bool(
            d.get("needs_assembly", False)
        ),
        member_read_ids=list(
            d.get("member_read_ids", []) or []
        ),
    )


def _build_one(task):
    idx, d = task

    npz_path = (
        _OUT
        / "npz"
        / f"candidate_{idx:07d}.npz"
    )

    meta_path = (
        _OUT
        / "meta"
        / f"candidate_{idx:07d}.json"
    )

    if _valid(npz_path, meta_path):
        return idx, "skip", ""

    try:
        cand = _candidate_from_dict(d)

        image, tokens, feat_meta = (
            _BUILDER.build(
                _ALN,
                _FASTA,
                cand,
            )
        )

        if tuple(image.shape) != (128, 22):
            raise RuntimeError(
                f"image shape {image.shape}"
            )

        if tuple(tokens.shape) != (1024, 18):
            raise RuntimeError(
                f"tokens shape {tokens.shape}"
            )

        support = float(
            cand.evidence.get(
                "support_count",
                cand.evidence.get(
                    "softclip",
                    0.0,
                )
                + cand.evidence.get(
                    "split",
                    0.0,
                )
                + cand.evidence.get(
                    "indel",
                    0.0,
                ),
            )
        )

        coverage = build_coverage_features(
            candidate_score=float(
                cand.score
            ),
            depth_mean=float(
                cand.evidence.get(
                    "depth_mean",
                    1.0,
                )
            ),
            support=support,
            depth_shift=float(
                cand.evidence.get(
                    "depth_shift",
                    0.0,
                )
            ),
            mapq_mean=float(
                cand.evidence.get(
                    "mapq_mean",
                    0.0,
                )
            ),
            strand_imbalance=float(
                cand.evidence.get(
                    "strand_imbalance",
                    0.0,
                )
            ),
            proposal_confidence=float(
                cand.evidence.get(
                    "confidence_score",
                    0.0,
                )
            ),
            proposal_uncertainty=float(
                cand.evidence.get(
                    "uncertainty_score",
                    1.0,
                )
            ),
            support_fraction=float(
                cand.evidence.get(
                    "support_fraction",
                    0.0,
                )
            ),
            repeat_flag=float(
                feat_meta.get(
                    "repeat_flag",
                    0.0,
                )
            ),
            pattern_consistency_score=float(
                cand.evidence.get(
                    "pattern_consistency_score",
                    0.0,
                )
            ),
            complex_read_ratio=float(
                cand.evidence.get(
                    "complex_read_ratio",
                    0.0,
                )
            ),
            orientation_flip_support=float(
                cand.evidence.get(
                    "orientation_flip_support",
                    0.0,
                )
            ),
            breakpoint_compactness=float(
                cand.evidence.get(
                    "breakpoint_compactness",
                    0.0,
                )
            ),
            clip_count=float(
                cand.evidence.get(
                    "clip_count",
                    0.0,
                )
            ),
            split_count=float(
                cand.evidence.get(
                    "split_count",
                    0.0,
                )
            ),
            indel_count=float(
                cand.evidence.get(
                    "indel_count",
                    0.0,
                )
            ),
            orientation_pattern_encoded=float(
                cand.evidence.get(
                    "orientation_pattern_encoded",
                    0.0,
                )
            ),
            structure_consistency_score=float(
                cand.evidence.get(
                    "structure_consistency_score",
                    0.0,
                )
            ),
            structure_support_reads=float(
                cand.evidence.get(
                    "structure_support_reads",
                    0.0,
                )
            ),
        )

        coverage = np.asarray(
            coverage,
            dtype=np.float32,
        )

        if tuple(coverage.shape) != (
            COVERAGE_FEATURE_DIM,
        ):
            raise RuntimeError(
                f"coverage shape {coverage.shape}"
            )

        meta = {
            "cache_index": idx,
            "chrom": cand.chrom,
            "candidate_start": int(
                cand.start
            ),
            "candidate_end": int(
                cand.end
            ),
            "candidate_score": float(
                cand.score
            ),
            "support": support,
            "depth_mean": float(
                cand.evidence.get(
                    "depth_mean",
                    1.0,
                )
            ),
            "proposal_id": str(
                getattr(
                    cand,
                    "proposal_id",
                    "",
                )
            ),
            "svtype_prior": str(
                getattr(
                    cand,
                    "svtype_prior",
                    "UNK",
                )
            ),
            "mate_chrom": getattr(
                cand,
                "mate_chrom",
                None,
            ),
            "mate_pos": getattr(
                cand,
                "mate_pos",
                None,
            ),
            "mate_orientation": getattr(
                cand,
                "mate_orientation",
                None,
            ),
            "orientation_pattern": getattr(
                cand,
                "orientation_pattern",
                ".",
            ),
            **feat_meta,
        }

        # ---------------------------------------------------------
        # PRECOMPUTED FORMAL DEL/INS REFINEMENT
        #
        # Same resolver and same fixed parameters as formal inference.
        # Do not persist the huge exact_evidence event list.
        # ---------------------------------------------------------
        _events = meta.get(
            "exact_evidence",
            [],
        )

        _precomputed = {}

        for _svtype in (
            "DEL",
            "INS",
        ):
            _r = refine_from_exact_evidence(
                _events,
                candidate_start=int(
                    meta["candidate_start"]
                ),
                candidate_end=int(
                    meta["candidate_end"]
                ),
                svtype=_svtype,
                min_support=2,
                min_mapq=10,
            )

            _precomputed[_svtype] = {
                "svtype": str(_r.svtype),
                "start": int(_r.start),
                "end": int(_r.end),
                "svlen": (
                    None
                    if _r.svlen is None
                    else int(_r.svlen)
                ),
                "support": int(_r.support),
                "applied": bool(_r.applied),
                "source": str(_r.source),
                "position_mad": float(
                    _r.position_mad
                ),
            }

        meta["precomputed_refinement_v1"] = (
            _precomputed
        )

        meta.pop(
            "exact_evidence",
            None,
        )

        meta.pop(
            "exact_evidence_compact_v1",
            None,
        )

        meta = _jsonable(meta)

        tmp_npz = Path(
            str(npz_path)
            + f".tmp.{os.getpid()}"
        )

        with tmp_npz.open("wb") as fh:
            np.savez(
                fh,
                image=np.asarray(
                    image,
                    dtype=np.float32,
                ),
                tokens=np.asarray(
                    tokens,
                    dtype=np.float32,
                ),
                coverage_features=coverage,
            )

        os.replace(
            tmp_npz,
            npz_path,
        )

        tmp_meta = Path(
            str(meta_path)
            + f".tmp.{os.getpid()}"
        )

        tmp_meta.write_text(
            json.dumps(
                meta,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        os.replace(
            tmp_meta,
            meta_path,
        )

        return idx, "built", ""

    except Exception as e:
        return idx, "failed", repr(e)


def _load_current_candidates(
    proposals_jsonl,
    max_candidates,
):
    # Reuse EXACT current infer.py proposal parser.
    infer_path = (
        ROOT
        / "scripts"
        / "infer.py"
    )

    spec = (
        importlib.util
        .spec_from_file_location(
            "svfusionnet_current_infer_cli",
            infer_path,
        )
    )

    mod = (
        importlib.util
        .module_from_spec(spec)
    )

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    candidates = (
        mod.load_candidates_from_jsonl(
            proposals_jsonl
        )
    )

    if max_candidates > 0:
        candidates = candidates[
            :max_candidates
        ]

    out = []

    for c in candidates:
        out.append(
            {
                "chrom": c.chrom,
                "start": int(c.start),
                "end": int(c.end),
                "score": float(c.score),
                "evidence": dict(
                    c.evidence
                ),
                "proposal_id": getattr(
                    c,
                    "proposal_id",
                    "",
                ),
                "svtype_prior": getattr(
                    c,
                    "svtype_prior",
                    "UNK",
                ),
                "orientation_pattern": getattr(
                    c,
                    "orientation_pattern",
                    ".",
                ),
                "mate_chrom": getattr(
                    c,
                    "mate_chrom",
                    None,
                ),
                "mate_pos": getattr(
                    c,
                    "mate_pos",
                    None,
                ),
                "mate_orientation": getattr(
                    c,
                    "mate_orientation",
                    None,
                ),
                "member_read_ids": list(
                    getattr(
                        c,
                        "member_read_ids",
                        [],
                    )
                    or []
                ),
                "complex_event": bool(
                    getattr(
                        c,
                        "complex_event",
                        False,
                    )
                ),
                "needs_assembly": bool(
                    getattr(
                        c,
                        "needs_assembly",
                        False,
                    )
                ),
            }
        )

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--proposals-jsonl",
        required=True,
    )

    ap.add_argument(
        "--bam",
        required=True,
    )

    ap.add_argument(
        "--fasta",
        required=True,
    )

    ap.add_argument(
        "--out-dir",
        required=True,
    )

    ap.add_argument(
        "--max-candidates",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    ap.add_argument(
        "--max-inflight",
        type=int,
        default=32,
    )

    args = ap.parse_args()

    out = Path(args.out_dir)

    (out / "npz").mkdir(
        parents=True,
        exist_ok=True,
    )

    (out / "meta").mkdir(
        parents=True,
        exist_ok=True,
    )

    candidates = (
        _load_current_candidates(
            args.proposals_jsonl,
            args.max_candidates,
        )
    )

    total = len(candidates)

    print(
        "=" * 78,
        flush=True,
    )
    print(
        "V12 PERMANENT INFERENCE CACHE",
        flush=True,
    )
    print(
        "=" * 78,
        flush=True,
    )
    print(
        "candidates =",
        total,
        flush=True,
    )
    print(
        "workers =",
        args.workers,
        flush=True,
    )

    existing = 0
    tasks = []

    for i, d in enumerate(
        candidates
    ):
        npz = (
            out
            / "npz"
            / f"candidate_{i:07d}.npz"
        )
        meta = (
            out
            / "meta"
            / f"candidate_{i:07d}.json"
        )

        if _valid(npz, meta):
            existing += 1
        else:
            tasks.append(
                (i, d)
            )

    print(
        "resume existing =",
        existing,
        flush=True,
    )
    print(
        "remaining =",
        len(tasks),
        flush=True,
    )

    start = time.perf_counter()

    built = 0
    failed = 0
    processed = 0

    ctx = mp.get_context(
        "spawn"
    )

    task_iter = iter(tasks)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(
            args.bam,
            args.fasta,
            str(out),
        ),
    ) as ex:

        pending = {}

        def submit_next():
            try:
                t = next(task_iter)
            except StopIteration:
                return False

            f = ex.submit(
                _build_one,
                t,
            )

            pending[f] = t[0]
            return True

        for _ in range(
            min(
                args.max_inflight,
                len(tasks),
            )
        ):
            submit_next()

        while pending:

            done, _ = wait(
                pending,
                return_when=FIRST_COMPLETED,
            )

            for f in done:

                idx = pending.pop(f)

                try:
                    _, status, err = (
                        f.result()
                    )
                except Exception as e:
                    status = "failed"
                    err = repr(e)

                processed += 1

                if status == "built":
                    built += 1

                elif status == "failed":
                    failed += 1

                    print(
                        f"ERROR {idx}: {err}",
                        flush=True,
                    )

                submit_next()

                if (
                    processed % 100 == 0
                    or not pending
                ):
                    elapsed = (
                        time.perf_counter()
                        - start
                    )

                    done_total = (
                        existing
                        + built
                    )

                    rate = (
                        processed / elapsed
                        if elapsed > 0
                        else 0.0
                    )

                    remain = (
                        total
                        - done_total
                    )

                    eta = (
                        remain / rate
                        if rate > 0
                        else 0.0
                    )

                    print(
                        f"[CACHE] "
                        f"{done_total}/{total} "
                        f"({100*done_total/max(1,total):.1f}%) "
                        f"built={built} "
                        f"failed={failed} "
                        f"rate={rate:.2f}/s "
                        f"ETA={eta/60:.1f}min",
                        flush=True,
                    )

    manifest = (
        out
        / "manifest.jsonl"
    )

    good = 0

    with manifest.open(
        "w",
        encoding="utf-8",
    ) as fout:

        for i in range(total):

            npz = (
                out
                / "npz"
                / f"candidate_{i:07d}.npz"
            )

            meta_path = (
                out
                / "meta"
                / f"candidate_{i:07d}.json"
            )

            if not _valid(
                npz,
                meta_path,
            ):
                continue

            m = json.loads(
                meta_path.read_text(
                    encoding="utf-8"
                )
            )

            m["npz_path"] = str(
                npz.resolve()
            )

            fout.write(
                json.dumps(
                    m,
                    ensure_ascii=False,
                )
                + "\n"
            )

            good += 1

    summary = {
        "total": total,
        "valid": good,
        "failed_this_run": failed,
        "workers": args.workers,
        "image_shape": [128, 22],
        "tokens_shape": [1024, 18],
        "coverage_dim": (
            COVERAGE_FEATURE_DIM
        ),
        "proposals_jsonl": str(
            Path(
                args.proposals_jsonl
            ).resolve()
        ),
        "bam": str(
            Path(args.bam).resolve()
        ),
        "fasta": str(
            Path(args.fasta).resolve()
        ),
    }

    (
        out
        / "cache_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    if (
        good == total
        and failed == 0
    ):
        print(
            "V12 INFERENCE CACHE PASS",
            flush=True,
        )
    else:
        print(
            "V12 INFERENCE CACHE PARTIAL "
            "- rerun same command to resume",
            flush=True,
        )


if __name__ == "__main__":
    main()
