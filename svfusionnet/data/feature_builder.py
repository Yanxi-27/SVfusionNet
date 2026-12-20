from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pysam

from .candidate_recall import Candidate


def _resolve_reference_chrom(references, chrom: str) -> str:
    if chrom in references:
        return chrom

    candidates = []
    if chrom.startswith("chr"):
        candidates.append(chrom[3:])
    else:
        candidates.append(f"chr{chrom}")

    if chrom in {"M", "MT", "chrM", "chrMT"}:
        candidates.extend(["MT", "M", "chrM", "chrMT"])

    for candidate in candidates:
        if candidate in references:
            return candidate

    raise KeyError(f"Unable to resolve chromosome name '{chrom}' against reference names")


@dataclass
class FeatureConfig:
    window_bp: int = 2048
    image_channels: int = 7
    image_height: int = 64
    image_width: int = 256
    token_length: int = 32
    token_dim: int = 16
    # ── v7: use per-read + per-position features instead of pileup image ─
    use_v7: bool = True
    max_reads: int = 128
    per_read_dim: int = 22
    pos_resolution: int = 1024
    per_pos_dim: int = 18


class FeatureBuilder:
    """Build dual-modality features for each candidate window."""

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg

        # Exact regional count_coverage cache.
        # One FeatureBuilder lives for the whole worker process, so
        # nearby genomic candidates can reuse the same BAM coverage.
        self._coverage_cache = {}
        self._coverage_cache_max_blocks = 8

        # 16 kb comfortably contains many overlapping 2 kb candidate
        # windows while requiring only ~256 KB float32 coverage/block.
        self._coverage_block_bp = max(
            16384,
            int(self.cfg.window_bp) * 8,
        )

    def _coverage_for_window(
        self,
        aln: pysam.AlignmentFile,
        chrom: str,
        start: int,
        end: int,
    ) -> np.ndarray:
        """Exact count_coverage slice with bounded regional reuse."""

        start = int(start)
        end = int(end)
        width = end - start
        aln_id = id(aln)

        # First try an already-computed regional block.
        for key, block_cov in self._coverage_cache.items():

            (
                cached_aln_id,
                cached_chrom,
                block_start,
                block_end,
            ) = key

            if (
                cached_aln_id == aln_id
                and cached_chrom == chrom
                and block_start <= start
                and end <= block_end
            ):
                left = (
                    start
                    - block_start
                )

                right = (
                    left
                    + width
                )

                return block_cov[
                    :,
                    left:right,
                ]

        chrom_len = (
            aln.get_reference_length(
                chrom
            )
        )

        block_bp = max(
            int(
                self._coverage_block_bp
            ),
            width,
        )

        pad = max(
            0,
            (
                block_bp
                - width
            ) // 2,
        )

        block_start = max(
            0,
            start - pad,
        )

        block_end = min(
            chrom_len,
            block_start
            + block_bp,
        )

        # Keep full block size near the chromosome end when possible.
        if (
            block_end
            - block_start
            < block_bp
            and block_end
            == chrom_len
        ):
            block_start = max(
                0,
                block_end
                - block_bp,
            )

        block_cov = np.asarray(
            aln.count_coverage(
                chrom,
                start=block_start,
                stop=block_end,
                quality_threshold=0,
            ),
            dtype=np.float32,
        )

        key = (
            aln_id,
            chrom,
            block_start,
            block_end,
        )

        self._coverage_cache[
            key
        ] = block_cov

        # Tiny bounded LRU-like cache.
        while (
            len(
                self._coverage_cache
            )
            > self._coverage_cache_max_blocks
        ):
            oldest = next(
                iter(
                    self._coverage_cache
                )
            )

            self._coverage_cache.pop(
                oldest
            )

        left = (
            start
            - block_start
        )

        right = (
            left
            + width
        )

        return block_cov[
            :,
            left:right,
        ]

    def build(
        self,
        aln: pysam.AlignmentFile,
        fasta: pysam.FastaFile,
        candidate: Candidate,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:

        bam_chrom = (
            _resolve_reference_chrom(
                aln.references,
                candidate.chrom,
            )
        )

        chrom_len = (
            aln.get_reference_length(
                bam_chrom
            )
        )

        half = (
            self.cfg.window_bp
            // 2
        )

        sites = [
            (
                bam_chrom,
                int(
                    candidate.start
                ),
                candidate.chrom,
            )
        ]

        is_ins = (
            str(
                candidate.svtype_prior
            ).upper()
            == "INS"
        )

        # INS is one breakpoint but the model has two endpoint slots.
        if is_ins:

            sites.append(
                (
                    bam_chrom,
                    int(
                        candidate.start
                    ),
                    candidate.chrom,
                )
            )

        elif (
            candidate.mate_chrom
            is not None
            and candidate.mate_pos
            is not None
        ):

            sites.append(
                (
                    _resolve_reference_chrom(
                        aln.references,
                        candidate.mate_chrom,
                    ),
                    int(
                        candidate.mate_pos
                    ),
                    candidate.mate_chrom,
                )
            )

        else:

            sites.append(
                (
                    bam_chrom,
                    int(
                        candidate.end
                    ),
                    candidate.chrom,
                )
            )

        images = []
        token_parts = []
        repeats = []
        exact_evidence = []

        # Only used when INS repeats exactly the same breakpoint.
        ins_site_cache = {}

        for slot, (
            site_chrom,
            anchor,
            ref_chrom,
        ) in enumerate(
            sites
        ):

            length = (
                aln.get_reference_length(
                    site_chrom
                )
            )

            region_start = max(
                0,
                min(
                    anchor
                    - half,
                    length
                    - self.cfg.window_bp,
                ),
            )

            region_end = min(
                length,
                region_start
                + self.cfg.window_bp,
            )

            site_key = (
                site_chrom,
                int(anchor),
                int(region_start),
                int(region_end),
            )

            # ========================================================
            # INS duplicated slot.
            #
            # Old implementation recomputed the SAME genomic window
            # twice.  Reuse it exactly and only change the explicit
            # slot feature / event slot metadata.
            # ========================================================

            if (
                is_ins
                and site_key
                in ins_site_cache
            ):

                cached = (
                    ins_site_cache[
                        site_key
                    ]
                )

                repeats.append(
                    cached[
                        "repeat"
                    ]
                )

                for event in cached[
                    "events"
                ]:

                    copied = dict(
                        event
                    )

                    copied[
                        "slot"
                    ] = int(
                        slot
                    )

                    copied[
                        "anchor"
                    ] = int(
                        anchor
                    )

                    exact_evidence.append(
                        copied
                    )

                reads = cached[
                    "reads"
                ].copy()

                valid = (
                    reads[
                        :,
                        21,
                    ]
                    == 1.0
                )

                reads[
                    valid,
                    20,
                ] = float(
                    slot
                )

                images.append(
                    reads[
                        :
                        self.cfg.max_reads
                        // 2
                    ]
                )

                token_parts.append(
                    cached[
                        "token"
                    ].copy()
                )

                continue

            repeat = (
                self._repeat_features(
                    fasta,
                    _resolve_reference_chrom(
                        fasta.references,
                        ref_chrom,
                    ),
                    region_start,
                    region_end,
                )
            )

            repeats.append(
                repeat
            )

            window_reads = [
                read
                for read
                in aln.fetch(
                    site_chrom,
                    region_start,
                    region_end,
                )
                if not (
                    read.is_unmapped
                    or read.is_secondary
                    or read.is_duplicate
                )
            ]

            events = (
                self._extract_exact_evidence(
                    window_reads,
                    site_chrom=site_chrom,
                    anchor=anchor,
                    slot=slot,
                    member_read_ids=(
                        candidate.member_read_ids
                    ),
                )
            )

            exact_evidence.extend(
                events
            )

            pos = (
                self._position_features(
                    aln,
                    site_chrom,
                    region_start,
                    region_end,
                    window_reads=(
                        window_reads
                    ),
                )
            )

            reads = (
                self._build_read_features(
                    aln,
                    site_chrom,
                    region_start,
                    region_end,
                    anchor=anchor,
                    slot=slot,
                    window_reads=(
                        window_reads
                    ),
                )
            )

            token_part = (
                self._build_pos_features(
                    pos
                )[::2]
            )

            images.append(
                reads[
                    :
                    self.cfg.max_reads
                    // 2
                ]
            )

            token_parts.append(
                token_part
            )

            if is_ins:

                ins_site_cache[
                    site_key
                ] = {
                    "repeat": repeat,
                    "events": events,
                    "reads": reads,
                    "token": token_part,
                }

        image = np.concatenate(
            images,
            axis=0,
        )

        tokens = np.concatenate(
            token_parts,
            axis=0,
        )

        repeat_content = max(
            x[0]
            for x in repeats
        )

        repeat_flag = max(
            x[1]
            for x in repeats
        )

        meta = {
            "chrom": candidate.chrom,
            "region_start": region_start,
            "region_end": region_end,
            "candidate_start": (
                candidate.start
            ),
            "candidate_end": (
                candidate.end
            ),
            "candidate_score": (
                candidate.score
            ),
            "repeat_content": (
                repeat_content
            ),
            "repeat_flag": (
                repeat_flag
            ),
            "exact_evidence": (
                exact_evidence
            ),
        }

        return (
            image.astype(
                np.float32
            ),
            tokens.astype(
                np.float32
            ),
            meta,
        )

    @staticmethod
    def _extract_exact_evidence(
        window_reads,
        *,
        site_chrom: str,
        anchor: int,
        slot: int,
        member_read_ids=None,
    ):
        """Retain compact exact alignment events from an existing read window.

        IMPORTANT:
        - No BAM fetch occurs here.
        - The same ``window_reads`` used by the neural feature builder are reused.
        - Raw read sequences are not retained.
        - These events may refine coordinates but never determine SVTYPE.
        """
        events = []
        member_set = set(member_read_ids or [])

        for read in window_reads:
            if (
                read.is_unmapped
                or read.is_secondary
                or read.is_duplicate
            ):
                continue

            read_id = str(read.query_name)
            mapq = int(read.mapping_quality)

            # Keep the same minimum quality as the neural read representation.
            if mapq < 5:
                continue

            is_member = (
                read_id in member_set
                if member_set
                else False
            )

            cigar = read.cigartuples or []
            ref_pos = int(read.reference_start)

            # --------------------------------------------------------
            # Terminal soft clips
            # --------------------------------------------------------
            if cigar:
                first_op, first_len = cigar[0]
                last_op, last_len = cigar[-1]

                if first_op == 4 and first_len >= 20:
                    events.append(
                        {
                            "kind": "SOFTCLIP",
                            "read_id": read_id,
                            "chrom": site_chrom,
                            "start": int(read.reference_start),
                            "end": int(read.reference_start),
                            "length": int(first_len),
                            "side": "LEFT",
                            "mapq": mapq,
                            "is_reverse": bool(read.is_reverse),
                            "is_member": is_member,
                            "slot": int(slot),
                            "anchor": int(anchor),
                        }
                    )

                if (
                    last_op == 4
                    and last_len >= 20
                    and read.reference_end is not None
                ):
                    pos = int(read.reference_end) - 1

                    events.append(
                        {
                            "kind": "SOFTCLIP",
                            "read_id": read_id,
                            "chrom": site_chrom,
                            "start": pos,
                            "end": pos,
                            "length": int(last_len),
                            "side": "RIGHT",
                            "mapq": mapq,
                            "is_reverse": bool(read.is_reverse),
                            "is_member": is_member,
                            "slot": int(slot),
                            "anchor": int(anchor),
                        }
                    )

            # --------------------------------------------------------
            # Exact CIGAR insertion / deletion
            # --------------------------------------------------------
            for op, length in cigar:

                if op in (0, 7, 8):
                    ref_pos += int(length)
                    continue

                if op == 1:
                    if length >= 30:
                        events.append(
                            {
                                "kind": "INS",
                                "read_id": read_id,
                                "chrom": site_chrom,
                                "start": int(ref_pos),
                                "end": int(ref_pos),
                                "length": int(length),
                                "mapq": mapq,
                                "is_reverse": bool(read.is_reverse),
                                "is_member": is_member,
                                "slot": int(slot),
                                "anchor": int(anchor),
                            }
                        )
                    continue

                if op == 2:
                    if length >= 30:
                        events.append(
                            {
                                "kind": "DEL",
                                "read_id": read_id,
                                "chrom": site_chrom,
                                "start": int(ref_pos),
                                "end": int(ref_pos + length),
                                "length": int(length),
                                "mapq": mapq,
                                "is_reverse": bool(read.is_reverse),
                                "is_member": is_member,
                                "slot": int(slot),
                                "anchor": int(anchor),
                            }
                        )

                    ref_pos += int(length)
                    continue

                if op == 3:
                    ref_pos += int(length)
                    continue

            # --------------------------------------------------------
            # Supplementary record itself
            # --------------------------------------------------------
            if read.is_supplementary:
                events.append(
                    {
                        "kind": "SUPPLEMENTARY",
                        "read_id": read_id,
                        "chrom": site_chrom,
                        "start": int(read.reference_start),
                        "end": int(
                            read.reference_end
                            if read.reference_end is not None
                            else read.reference_start
                        ),
                        "length": 0,
                        "mapq": mapq,
                        "is_reverse": bool(read.is_reverse),
                        "is_member": is_member,
                        "slot": int(slot),
                        "anchor": int(anchor),
                    }
                )

            # --------------------------------------------------------
            # SA connections.
            # SA POS is 1-based; convert to 0-based.
            # --------------------------------------------------------
            if read.has_tag("SA"):
                sa_text = str(read.get_tag("SA"))

                for item in sa_text.rstrip(";").split(";"):
                    fields = item.split(",")

                    if len(fields) < 6:
                        continue

                    mate_chrom = fields[0]

                    try:
                        mate_pos = max(
                            0,
                            int(fields[1]) - 1,
                        )
                        mate_mapq = int(fields[4])
                    except ValueError:
                        continue

                    mate_strand = fields[2]

                    events.append(
                        {
                            "kind": "SA",
                            "read_id": read_id,
                            "chrom": site_chrom,
                            "start": int(read.reference_start),
                            "end": int(
                                read.reference_end
                                if read.reference_end is not None
                                else read.reference_start
                            ),
                            "length": 0,
                            "mapq": mapq,
                            "is_reverse": bool(read.is_reverse),
                            "is_member": is_member,
                            "slot": int(slot),
                            "anchor": int(anchor),
                            "mate_chrom": mate_chrom,
                            "mate_pos": int(mate_pos),
                            "mate_strand": mate_strand,
                            "mate_mapq": int(mate_mapq),
                            "sa_cigar": fields[3],
                        }
                    )

        return events


    def _repeat_features(self, fasta: pysam.FastaFile, chrom: str, start: int, end: int) -> Tuple[float, float]:
        seq = fasta.fetch(chrom, start, end).upper()
        if not seq:
            return 0.0, 0.0

        bases = ["A", "C", "G", "T"]
        counts = np.asarray([seq.count(base) for base in bases], dtype=np.float32)
        probs = counts / max(1.0, counts.sum())
        entropy = float(-(probs[probs > 0] * np.log2(probs[probs > 0])).sum()) if probs.sum() > 0 else 0.0
        entropy_norm = entropy / 2.0

        max_run = 1
        cur_run = 1
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1

        repeat_content = float(min(1.0, max(0.0, 1.0 - entropy_norm + max(0, max_run - 6) / max(1.0, len(seq) / 8.0))))
        repeat_flag = 1.0 if repeat_content >= 0.45 else 0.0
        return repeat_content, repeat_flag

    def _position_features(
        self,
        aln: pysam.AlignmentFile,
        chrom: str,
        start: int,
        end: int,
        *,
        window_reads=None,
    ) -> Dict[str, np.ndarray]:

        width = (
            end
            - start
        )

        # Exact slice from the regional pysam count_coverage cache.
        cov = (
            self._coverage_for_window(
                aln,
                chrom,
                start,
                end,
            )
        )

        depth = cov.sum(
            axis=0
        )

        ref_major = cov.max(
            axis=0
        )

        mismatch_ratio = np.where(
            depth > 0,
            (
                depth
                - ref_major
            )
            / np.maximum(
                depth,
                1.0,
            ),
            0.0,
        )

        softclip = np.zeros(
            width,
            dtype=np.float32,
        )

        ins_signal = np.zeros(
            width,
            dtype=np.float32,
        )

        split = np.zeros(
            width,
            dtype=np.float32,
        )

        # Difference arrays give the same final per-position signals
        # while avoiding repeated long slice updates.
        mapq_diff = np.zeros(
            width + 1,
            dtype=np.float32,
        )

        forward_diff = np.zeros(
            width + 1,
            dtype=np.float32,
        )

        reverse_diff = np.zeros(
            width + 1,
            dtype=np.float32,
        )

        del_diff = np.zeros(
            width + 1,
            dtype=np.float32,
        )

        reads_iter = (
            window_reads
            if window_reads
            is not None
            else aln.fetch(
                chrom,
                start,
                end,
            )
        )

        for read in reads_iter:

            if (
                read.is_unmapped
                or read.is_secondary
                or read.is_duplicate
            ):
                continue

            r_start = max(
                start,
                read.reference_start,
            )

            r_end = min(
                end,
                (
                    read.reference_end
                    or read.reference_start
                ),
            )

            if (
                r_end
                <= r_start
            ):
                continue

            rs = (
                r_start
                - start
            )

            re = (
                r_end
                - start
            )

            mq = float(
                read.mapping_quality
            )

            mapq_diff[
                rs
            ] += mq

            mapq_diff[
                re
            ] -= mq

            if read.is_reverse:

                reverse_diff[
                    rs
                ] += 1.0

                reverse_diff[
                    re
                ] -= 1.0

            else:

                forward_diff[
                    rs
                ] += 1.0

                forward_diff[
                    re
                ] -= 1.0

            cigar = (
                read.cigartuples
                or []
            )

            if cigar:

                first_op, first_len = (
                    cigar[0]
                )

                last_op, last_len = (
                    cigar[-1]
                )

                if (
                    first_op == 4
                    and first_len
                    >= 20
                ):

                    pos = max(
                        0,
                        min(
                            width
                            - 1,
                            read.reference_start
                            - start,
                        ),
                    )

                    softclip[
                        pos
                    ] += 1.0

                if (
                    last_op == 4
                    and last_len
                    >= 20
                    and read.reference_end
                    is not None
                ):

                    pos = max(
                        0,
                        min(
                            width
                            - 1,
                            read.reference_end
                            - 1
                            - start,
                        ),
                    )

                    softclip[
                        pos
                    ] += 1.0

                cursor = (
                    read.reference_start
                )

                for (
                    op,
                    length,
                ) in cigar:

                    if op in (
                        0,
                        7,
                        8,
                    ):

                        cursor += (
                            length
                        )

                    elif op in (
                        2,
                        3,
                    ):

                        a = max(
                            start,
                            cursor,
                        )

                        b = min(
                            end,
                            cursor
                            + length,
                        )

                        if b > a:

                            ia = (
                                a
                                - start
                            )

                            ib = (
                                b
                                - start
                            )

                            del_diff[
                                ia
                            ] += 1.0

                            del_diff[
                                ib
                            ] -= 1.0

                        cursor += (
                            length
                        )

                    elif op == 1:

                        pos = max(
                            0,
                            min(
                                width
                                - 1,
                                cursor
                                - start,
                            ),
                        )

                        ins_signal[
                            pos
                        ] += 1.0

            if (
                read.has_tag(
                    "SA"
                )
                or read.is_supplementary
            ):

                pos = max(
                    0,
                    min(
                        width
                        - 1,
                        read.reference_start
                        - start,
                    ),
                )

                split[
                    pos
                ] += 1.0

        mapq = np.cumsum(
            mapq_diff[:-1],
            dtype=np.float32,
        )

        forward = np.cumsum(
            forward_diff[:-1],
            dtype=np.float32,
        )

        reverse = np.cumsum(
            reverse_diff[:-1],
            dtype=np.float32,
        )

        del_signal = np.cumsum(
            del_diff[:-1],
            dtype=np.float32,
        )

        mapq = np.where(
            depth > 0,
            mapq
            / np.maximum(
                depth,
                1.0,
            ),
            0.0,
        )

        strand_balance = np.where(
            (
                forward
                + reverse
            )
            > 0,
            np.abs(
                forward
                - reverse
            )
            / np.maximum(
                forward
                + reverse,
                1.0,
            ),
            0.0,
        )

        return {
            "depth": depth,
            "mismatch": mismatch_ratio,
            "mapq": mapq,
            "softclip": softclip,
            "del_signal": del_signal,
            "ins_signal": ins_signal,
            "split": split,
            "strand": strand_balance,
            "forward": forward,
            "reverse": reverse,
        }

    def _build_read_features(
        self,
        aln: pysam.AlignmentFile,
        chrom: str,
        start: int,
        end: int,
        *,
        anchor: int | None = None,
        slot: int = 0,
        window_reads=None,
    ) -> np.ndarray:
        """Extract per-read alignment features [MAX_READS, PER_READ_DIM].

        Reads prioritised: soft-clip/split/supplementary first, then by MAPQ.
        All values are ratios (no absolute counts) for coverage-robustness.
        """
        max_reads = getattr(self.cfg, "max_reads", 128)
        per_read_dim = getattr(self.cfg, "per_read_dim", 22)
        window_size = max(1, end - start)
        anchor = (start + end) // 2 if anchor is None else anchor

        # Fetch & score reads
        reads = []
        for read in (
            window_reads
            if window_reads is not None
            else aln.fetch(chrom, start, end)
        ):
            if read.is_unmapped or read.is_secondary or read.is_duplicate:
                continue
            if read.mapping_quality < 5:
                continue
            # Score: soft-clip/split/supplementary → higher priority
            has_clip = 1 if (read.cigartuples and
                             (read.cigartuples[0][0] == 4 or read.cigartuples[-1][0] == 4)) else 0
            has_suppl = 1 if (read.has_tag("SA") or read.is_supplementary) else 0
            has_indel = any(op in (1, 2) and length >= 30 for op, length in (read.cigartuples or []))
            score = read.mapping_quality + has_clip * 30 + has_suppl * 20 + 50 * has_indel
            reads.append((score, read))

        reads.sort(key=lambda x: x[0], reverse=True)
        n_valid = min(len(reads), max_reads)

        feats = np.zeros((max_reads, per_read_dim), dtype=np.float32)
        for i in range(n_valid):
            _, read = reads[i]
            r_start = read.reference_start
            r_end = read.reference_end or (r_start + 1)
            read_len = max(1, r_end - r_start)
            # CIGAR stats
            total_del = 0.0
            total_ins = 0.0
            total_skip = 0.0
            left_clip = 0.0
            right_clip = 0.0
            match_bases = 0.0
            indels = []
            cursor = r_start
            if read.cigartuples:
                first_op, first_len = read.cigartuples[0]
                last_op, last_len = read.cigartuples[-1]
                if first_op == 4:
                    left_clip = float(first_len)
                if last_op == 4:
                    right_clip = float(last_len)
                for op, length in read.cigartuples:
                    if op in (0, 7, 8):
                        match_bases += float(length)
                    elif op == 2:
                        total_del += float(length)
                    elif op == 1:
                        total_ins += float(length)
                    elif op == 3:
                        total_skip += float(length)
                    if op in (1, 2) and length >= 30:
                        indels.append((abs(cursor - anchor), cursor, cursor + length if op == 2 else cursor, length, op))
                    if op in (0, 2, 3, 7, 8):
                        cursor += length
            nm = float(read.get_tag("NM")) if read.has_tag("NM") else 0.0

            feats[i, 0] = max(0.0, min(1.0, (r_start - start) / window_size))    # offset_s
            feats[i, 1] = max(0.0, min(1.0, (r_end - start) / window_size))       # offset_e
            feats[i, 2] = min(1.0, read_len / 20000.0)                             # read_len
            feats[i, 3] = min(1.0, read.mapping_quality / 60.0)                    # MAPQ
            feats[i, 4] = 1.0 if read.is_reverse else 0.0                          # is_rev
            feats[i, 5] = 1.0 if (read.has_tag("SA") or read.is_supplementary) else 0.0  # is_suppl
            feats[i, 6] = min(1.0, left_clip / max(1.0, read_len))                 # left_clip
            feats[i, 7] = min(1.0, right_clip / max(1.0, read_len))                # right_clip
            feats[i, 8] = min(1.0, total_del / max(1.0, read_len))                 # del_len
            feats[i, 9] = min(1.0, total_ins / max(1.0, read_len))                 # ins_len
            feats[i, 10] = min(1.0, match_bases / max(1.0, read_len))              # match_ratio
            feats[i, 11] = min(1.0, total_skip / max(1.0, read_len))               # skip
            feats[i, 12] = min(1.0, nm / max(1.0, read_len))                       # NM_ratio
            feats[i, 13] = min(1.0, (total_del + total_ins) / max(1.0, read_len))  # indel_density

            if indels:
                _, left, right, length, op = min(indels)
                feats[i, 14] = (left - anchor) / 500.0
                feats[i, 15] = (right - anchor) / 500.0
                feats[i, 16] = np.log1p(length)
                feats[i, 17] = -1.0 if op == 2 else 1.0
            elif left_clip or right_clip:
                point = r_start if left_clip and (not right_clip or abs(r_start-anchor) <= abs(r_end-anchor)) else r_end - 1
                feats[i, 14] = (point - anchor) / 500.0
                feats[i, 15] = feats[i, 14]
                feats[i, 16] = np.log1p(max(left_clip, right_clip))
                feats[i, 17] = 2.0 if read.has_tag("SA") else 3.0
            feats[i, 18] = float(read.has_tag("SA"))
            feats[i, 19] = float(read.is_supplementary)
            feats[i, 20] = float(slot)
            feats[i, 21] = 1.0  # valid read; padding stays exactly zero

        return feats  # [MAX_READS, PER_READ_DIM]

    def _build_pos_features(self, pos: Dict[str, np.ndarray]) -> np.ndarray:
        """Build per-position statistics [POS_RESOLUTION, PER_POS_DIM].

        2048bp → 2bp bins → 1024 positions. All values are ratios.
        No GC/entropy (static; available via evidence repeat_flag).
        """
        pos_res = getattr(self.cfg, "pos_resolution", 1024)
        per_pos_dim = getattr(self.cfg, "per_pos_dim", 18)
        width = pos["depth"].shape[0]
        bin_size = max(1, width // pos_res)

        depth = pos["depth"]
        global_max_depth = max(1.0, float(depth.max()))
        global_mean_depth = max(1.0, float(depth.mean()))

        feats = np.zeros((pos_res, per_pos_dim), dtype=np.float32)

        for b in range(pos_res):
            s = b * bin_size
            e = min(width, s + bin_size)
            if s >= e:
                continue
            d = depth[s:e]
            d_mean = float(d.mean())
            d_max = max(1.0, float(d.max()))
            fwd = pos.get("forward", np.zeros(width))[s:e] if "forward" in pos else np.zeros(e - s)
            rev = pos.get("reverse", np.zeros(width))[s:e] if "reverse" in pos else np.zeros(e - s)
            sc = pos["softclip"][s:e]
            sp = pos["split"][s:e]
            ind = pos["del_signal"][s:e]
            ins = pos["ins_signal"][s:e]
            mq = pos["mapq"][s:e]
            mm = pos["mismatch"][s:e]
            st = pos["strand"][s:e]
            n = max(1, e - s)
            fwd_sum = float(fwd.sum())
            rev_sum = float(rev.sum())
            total = fwd_sum + rev_sum

            feats[b, 0] = min(1.0, d_mean / global_max_depth)                       # depth norm
            feats[b, 1] = fwd_sum / max(1.0, total)                                 # fwd_ratio
            feats[b, 2] = rev_sum / max(1.0, total)                                 # rev_ratio
            feats[b, 3] = min(1.0, float(mq.mean()) / 60.0)                         # MAPQ_mean
            feats[b, 4] = min(1.0, float(mq.max()) / 60.0)                          # MAPQ_max
            feats[b, 5] = min(1.0, float(sc.sum()) / n)                              # softclip_dens
            feats[b, 6] = min(1.0, float(sp.sum()) / n)                              # split_dens
            feats[b, 7] = min(1.0, float(ind.sum()) / n)                             # del_ratio
            feats[b, 8] = min(1.0, float(ins.sum()) / n)                             # ins_ratio
            feats[b, 9] = min(1.0, float(mm.mean()))                                 # mismatch
            feats[b, 10] = min(1.0, float(st.mean()))                                # strand_bias
            feats[b, 11] = min(1.0, d_mean / max(1.0, global_mean_depth))           # depth_norm2
            feats[b, 12] = min(1.0, d_max / max(1.0, global_mean_depth))            # depth_peak
            feats[b, 13] = min(1.0, float(mq.std()) / 30.0)                         # MAPQ_std
            feats[b, 14] = 0.0  # placeholder (was GC)
            feats[b, 15] = 0.0  # placeholder (was entropy)
            feats[b, 16] = min(1.0, d_mean / max(1.0, global_max_depth * 0.5))     # depth_quantile
            feats[b, 17] = float(sc.sum() + sp.sum()) / max(1.0, n)                # VAF_proxy

        return feats  # [POS_RESOLUTION, PER_POS_DIM]
