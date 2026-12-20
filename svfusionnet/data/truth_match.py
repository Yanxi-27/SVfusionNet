from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import pysam

# Position-first defaults for frozen training labels. Strict Truvari-style matching
# remains available explicitly for final evaluation/audit.
REFDIST = 500
SIZE_LO = 0.7
SIZE_HI = 1.3

_KNOWN_TYPES = {"DEL", "INS", "DUP", "INV", "BND"}


def _normalize_chrom(chrom: str) -> str:
    """Use one contig spelling for truth, proposals, and BED/caller evidence."""
    value = str(chrom)
    if value.startswith("chr"):
        value = value[3:]
    if value in {"M", "MT"}:
        return "MT"
    return value


@dataclass
class TruthSV:
    vid: str
    chrom: str
    pos: int  # 0-based
    end: int  # 0-based, exclusive
    svtype: str
    svlen: int
    event_id: str | None = None
    mate_chrom: str | None = None
    mate_pos: int | None = None

    @property
    def size(self) -> int:
        if self.svtype == "INS":
            return abs(self.svlen) if self.svlen else 0
        return max(1, self.end - self.pos)


def _first(value):
    if isinstance(value, (tuple, list)):
        return value[0] if value else None
    return value


def _optional_info(rec, key: str):
    """Read an optional INFO field without requiring it in the VCF header.

    pysam raises ``ValueError: Invalid header`` for ``rec.info.get(key)`` when a
    producer omitted the corresponding INFO declaration.  EVENT/EVENTID/MATEID
    are optional for ordinary SV records, so a missing declaration must not make
    an otherwise valid truth VCF unloadable.
    """
    try:
        return _first(rec.info.get(key))
    except (KeyError, ValueError):
        return None


def _infer_svtype(ref: str, alt: str, info_svtype) -> str:
    raw = _first(info_svtype)
    if raw:
        t = str(raw).upper()
        if t == "TRA":
            t = "BND"
        if t in _KNOWN_TYPES:
            return t
    if "[" in alt or "]" in alt:
        return "BND"
    if alt and alt != "<*>" and not alt.startswith("<"):
        # explicit sequence ALT
        if len(alt) > len(ref):
            return "INS"
        if len(alt) < len(ref):
            return "DEL"
    if alt.startswith("<") and alt.endswith(">"):
        inner = alt[1:-1].split(":")[0].upper()
        return inner if inner in _KNOWN_TYPES else "UNK"
    return "UNK"


def load_truth_vcf(path: str) -> list[TruthSV]:
    """Load a truth VCF(.gz) into TruthSV records (0-based half-open coordinates).

    BND records are resolved in a second pass: MATEID links each breakend to its partner,
    so both ends carry mate_chrom/mate_pos.
    """
    raw: list[dict] = []
    with pysam.VariantFile(path) as vcf:
        for rec in vcf:
            info = rec.info
            svtype = _infer_svtype(
                rec.ref or "", (rec.alts or [""])[0] or "", _optional_info(rec, "SVTYPE")
            )
            if svtype == "UNK":
                continue
            pos = rec.pos - 1  # VCF is 1-based
            # END is a reserved VCF field. Depending on the pysam/htslib version and
            # header declaration, it may be available as rec.stop but absent from
            # rec.info.get("END"). Prefer the parsed half-open stop so a DEL is not
            # silently collapsed to a 1-bp event.
            end_value = rec.stop if rec.stop is not None else _optional_info(rec, "END")
            end = int(end_value or pos + 1)
            svlen_raw = _optional_info(rec, "SVLEN")
            svlen = int(svlen_raw) if svlen_raw is not None else end - pos
            if svtype == "INS":
                end = pos + 1
                svlen = abs(svlen)
            raw.append(
                {
                    "vid": str(rec.id) if rec.id else f"{rec.chrom}:{rec.pos}",
                    "chrom": _normalize_chrom(rec.chrom),
                    "pos": pos,
                    "end": end,
                    "svtype": svtype,
                    "svlen": svlen,
                    "event_id": _optional_info(rec, "EVENT") or _optional_info(rec, "EVENTID"),
                    "mateid": _optional_info(rec, "MATEID"),
                    "alt": (rec.alts or [""])[0],
                }
            )

    by_id = {r["vid"]: r for r in raw}
    truth: list[TruthSV] = []
    for r in raw:
        mate_chrom = mate_pos = None
        if r["svtype"] == "BND" and r["mateid"] and r["mateid"] in by_id:
            mate = by_id[r["mateid"]]
            mate_chrom, mate_pos = _normalize_chrom(mate["chrom"]), mate["pos"]
        if r["svtype"] == "BND" and mate_chrom is None:
            import re
            m = re.search(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]", r["alt"])
            if m:
                mate_chrom, mate_pos = _normalize_chrom(m.group(1)), int(m.group(2)) - 1
        truth.append(
            TruthSV(
                vid=r["vid"],
                chrom=r["chrom"],
                pos=r["pos"],
                end=r["end"],
                svtype=r["svtype"],
                svlen=r["svlen"],
                event_id=str(r["event_id"]) if r["event_id"] else None,
                mate_chrom=mate_chrom,
                mate_pos=mate_pos,
            )
        )
    return truth


def _candidate_size(candidate) -> int:
    # A proposal interval is an evidence cluster, not necessarily the SV body.
    # When the CIGAR-derived length is available, use it for every non-BND type;
    # the old INS-only branch made DEL diagnostics report the cluster width.
    if candidate.svtype_prior != "BND":
        try:
            svlen = abs(int(candidate.evidence.get("svlen", 0) or 0))
        except (TypeError, ValueError):
            svlen = 0
        if svlen > 0:
            return svlen
    return max(1, int(candidate.end) - int(candidate.start))


def _sizes_match(cand_size: int, truth_size: int, size_lo: float, size_hi: float) -> bool:
    # Strict audit mode requires a real size. Position-first training labels do not call
    # this function because a proposal interval is often only an evidence cluster.
    if cand_size <= 0 or truth_size <= 0:
        return False
    ratio = cand_size / truth_size
    return size_lo <= ratio <= size_hi


def match_candidates(
    candidates: list,
    truth: list[TruthSV],
    *,
    refdist: int = REFDIST,
    size_lo: float = SIZE_LO,
    size_hi: float = SIZE_HI,
    bnd_require_mate: bool = True,
    match_mode: str = "position",
) -> dict[str, dict]:
    """Greedy one-to-one match of candidates to truth SVs.

    A candidate matches a truth SV when: same chrom, same svtype, and
    |cand.start - truth.pos| <= refdist. ``match_mode='strict'`` additionally applies
    the size ratio to non-BND events. The default ``position`` mode is for training labels:
    candidate geometry is deliberately not required to be correct before the model learns
    to refine it. For BND, when both sides carry a
    mate, the mate must also be within refdist on the matching contig (mate-aware) unless
    `bnd_require_mate` is False. Each truth SV can be claimed by at most one candidate (the
    closest); leftovers stay unmatched.

    Returns {proposal_id: {truth_id, truth_type, distance, size_ratio, mate_ok}}.
    """
    if match_mode not in {"position", "strict"}:
        raise ValueError(f"unknown match_mode={match_mode!r}; expected 'position' or 'strict'")

    by_key: dict[tuple[str, str], list[TruthSV]] = {}
    for t in truth:
        by_key.setdefault((_normalize_chrom(t.chrom), t.svtype), []).append(t)
    for key in by_key:
        by_key[key].sort(key=lambda t: t.pos)

    # collect all viable (distance, candidate, truth) pairs, then assign greedily nearest-first
    pairs: list[tuple[int, str, TruthSV, tuple]] = []
    mate_ok_by_pair: dict[tuple[str, str], bool] = {}
    cand_by_id: dict[str, object] = {}
    for cand in candidates:
        cand_by_id[cand.proposal_id] = cand
        bucket = by_key.get((_normalize_chrom(cand.chrom), cand.svtype_prior))
        if not bucket:
            continue
        positions = [t.pos for t in bucket]
        lo = bisect_left(positions, int(cand.start) - refdist)
        hi = bisect_right(positions, int(cand.start) + refdist)
        cand_size = _candidate_size(cand)
        for t in bucket[lo:hi]:
            # BND has no meaningful scalar length; its identity is the pair of
            # breakends, so only endpoint proximity is checked below.
            if (
                match_mode == "strict"
                and t.svtype != "BND"
                and not _sizes_match(cand_size, t.size, size_lo, size_hi)
            ):
                continue
            mate_ok = True
            if cand.svtype_prior == "BND":
                cm = getattr(cand, "mate_chrom", None)
                cp = getattr(cand, "mate_pos", None)
                # A BND is not a single-endpoint event.  In strict frozen-label mode,
                # missing mate provenance must remain unknown rather than becoming a
                # positive merely because its local end is nearby.
                if bnd_require_mate:
                    if cm is None or cp is None or t.mate_chrom is None or t.mate_pos is None:
                        continue
                if cm is not None and cp is not None and t.mate_chrom is not None and t.mate_pos is not None:
                    mate_ok = (
                        _normalize_chrom(cm) == _normalize_chrom(t.mate_chrom)
                        and abs(int(cp) - int(t.mate_pos)) <= refdist
                    )
                    if bnd_require_mate and not mate_ok:
                        continue
            if t.svtype == "BND":
                if t.event_id:
                    claim_key = ("EVENT", str(t.event_id))
                elif t.mate_chrom is not None and t.mate_pos is not None:
                    endpoints = sorted(
                        (
                            f"{_normalize_chrom(t.chrom)}:{int(t.pos)}",
                            f"{_normalize_chrom(t.mate_chrom)}:{int(t.mate_pos)}",
                        )
                    )
                    claim_key = ("BND", endpoints[0], endpoints[1])
                else:
                    claim_key = ("RECORD", str(t.vid))
            else:
                claim_key = ("RECORD", str(t.vid))
            pairs.append((abs(int(cand.start) - t.pos), cand.proposal_id, t, claim_key))
            mate_ok_by_pair[(cand.proposal_id, t.vid)] = mate_ok

    pairs.sort(key=lambda p: p[0])
    assigned_candidates: set[str] = set()
    assigned_truth: set[tuple] = set()
    matches: dict[str, dict] = {}
    for distance, pid, t, claim_key in pairs:
        if pid in assigned_candidates or claim_key in assigned_truth:
            continue
        assigned_candidates.add(pid)
        assigned_truth.add(claim_key)
        cand_size = _candidate_size(cand_by_id[pid])
        matches[pid] = {
            "truth_id": t.vid,
            "truth_type": t.svtype,
            "truth_chrom": _normalize_chrom(t.chrom),
            "truth_pos": int(t.pos),
            "truth_end": int(t.end),
            "truth_svlen": int(t.svlen),
            "truth_mate_chrom": _normalize_chrom(t.mate_chrom) if t.mate_chrom else None,
            "truth_mate_pos": int(t.mate_pos) if t.mate_pos is not None else None,
            "distance": int(distance),
            "size_ratio": round(cand_size / t.size, 4) if (cand_size > 0 and t.size > 0) else None,
            "mate_ok": mate_ok_by_pair.get((pid, t.vid), True),
            "match_mode": match_mode,
        }
    return matches


class IntervalIndex:
    """Sorted interval index for 'is this position inside any interval' queries."""

    def __init__(self, bed_path: str | None):
        self._starts: dict[str, list[int]] = {}
        self._ends: dict[str, list[int]] = {}
        if not bed_path:
            return
        rows: dict[str, list[tuple[int, int]]] = {}
        with open(bed_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                f = line.split("\t")
                if len(f) < 3:
                    continue
                try:
                    rows.setdefault(_normalize_chrom(f[0]), []).append((int(f[1]), int(f[2])))
                except ValueError:
                    continue
        for chrom, ivs in rows.items():
            ivs.sort()
            merged: list[list[int]] = []
            for s, e in ivs:
                if merged and s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            self._starts[chrom] = [m[0] for m in merged]
            self._ends[chrom] = [m[1] for m in merged]

    def contains(self, chrom: str, pos: int) -> bool:
        starts = self._starts.get(_normalize_chrom(chrom))
        if not starts:
            return False
        i = bisect_right(starts, pos) - 1
        return i >= 0 and pos < self._ends[_normalize_chrom(chrom)][i]
