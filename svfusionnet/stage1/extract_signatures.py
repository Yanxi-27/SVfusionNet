from __future__ import annotations

import numpy as np
import pysam

from .schema import Signature


def _is_primary_contig(chrom: str) -> bool:
    if chrom.startswith("chr"):
        base = chrom[3:]
    else:
        base = chrom
    if base in {str(i) for i in range(1, 23)} | {"X", "Y", "M", "MT"}:
        return True
    return False


def _clip_signatures(read, min_softclip_len: int) -> list[Signature]:
    cigar = read.cigartuples or []
    if not cigar:
        return []

    read_id = read.query_name
    sa_tag = read.get_tag("SA") if read.has_tag("SA") else None
    is_supp = read.is_supplementary

    out: list[Signature] = []
    first_op, first_len = cigar[0]
    last_op, last_len = cigar[-1]

    if first_op == 4 and first_len >= min_softclip_len:
        pos = max(0, read.reference_start)
        out.append(
            Signature(
                chrom=read.reference_name,
                start=pos,
                end=pos + 1,
                kind="softclip",
                svtype_hint="UNK",
                mapq=float(read.mapping_quality),
                orientation="REV" if read.is_reverse else "FWD",
                read_id=read_id,
                sa_tag=sa_tag,
                is_supplementary=is_supp,
                metadata={"clip_side": "left", "clip_len": first_len},
            )
        )

    if last_op == 4 and last_len >= min_softclip_len and read.reference_end is not None:
        pos = max(0, read.reference_end - 1)
        out.append(
            Signature(
                chrom=read.reference_name,
                start=pos,
                end=pos + 1,
                kind="softclip",
                svtype_hint="UNK",
                mapq=float(read.mapping_quality),
                orientation="REV" if read.is_reverse else "FWD",
                read_id=read_id,
                sa_tag=sa_tag,
                is_supplementary=is_supp,
                metadata={"clip_side": "right", "clip_len": last_len},
            )
        )
    return out


def _indel_signatures(read, min_indel_len: int) -> list[Signature]:
    read_id = read.query_name
    sa_tag = read.get_tag("SA") if read.has_tag("SA") else None
    is_supp = read.is_supplementary

    out: list[Signature] = []
    cursor = read.reference_start
    for op, length in read.cigartuples or []:
        if op in (0, 7, 8):
            cursor += length
        elif op == 1:
            if length >= min_indel_len:
                out.append(
                    Signature(
                        chrom=read.reference_name,
                        start=max(0, cursor),
                        end=max(1, cursor + 1),
                        kind="indel",
                        svtype_hint="INS",
                        mapq=float(read.mapping_quality),
                        orientation="REV" if read.is_reverse else "FWD",
                        read_id=read_id,
                        sa_tag=sa_tag,
                        is_supplementary=is_supp,
                        metadata={"svlen": length},
                    )
                )
        elif op in (2, 3):
            if length >= min_indel_len:
                out.append(
                    Signature(
                        chrom=read.reference_name,
                        start=max(0, cursor),
                        end=max(cursor + 1, cursor + length),
                        kind="indel",
                        svtype_hint="DEL",
                        mapq=float(read.mapping_quality),
                        orientation="REV" if read.is_reverse else "FWD",
                        read_id=read_id,
                        sa_tag=sa_tag,
                        is_supplementary=is_supp,
                        metadata={"svlen": length},
                    )
                )
            cursor += length

    return out


def _cigar_ref_span(cigar_text: str) -> int:
    length = 0
    number = ""
    for char in cigar_text:
        if char.isdigit():
            number += char
            continue
        if number and char in {"M", "D", "N", "=", "X"}:
            length += int(number)
        number = ""
    return max(1, length)


def _sa_records(read) -> list[tuple[str, int, str, str]]:
    if not read.has_tag("SA"):
        return []

    records: list[tuple[str, int, str, str]] = []
    for item in read.get_tag("SA").rstrip(";").split(";"):
        fields = item.split(",")
        if len(fields) < 4:
            continue
        chrom, pos, strand, cigar = fields[:4]
        try:
            records.append((chrom, max(0, int(pos) - 1), strand, cigar))
        except ValueError:
            continue
    return records


def _split_svtype_hint(read, sa_chrom: str | None = None, sa_strand: str | None = None, sa_pos: int | None = None) -> str:
    current_strand = "-" if read.is_reverse else "+"
    if sa_chrom is None or sa_strand is None or sa_pos is None:
        return "UNK"
    if sa_chrom != read.reference_name:
        return "BND"
    if sa_strand != current_strand:
        return "INV"
    if abs(sa_pos - read.reference_start) >= 100_000:
        return "BND"
    return "UNK"


def _cigar_tuples_softclip_sides(cigar) -> set[str]:
    sides: set[str] = set()
    if not cigar:
        return sides
    if cigar[0][0] in (4, 5) and cigar[0][1] > 0:
        sides.add("left")
    if cigar[-1][0] in (4, 5) and cigar[-1][1] > 0:
        sides.add("right")
    return sides


def _cigar_string_softclip_sides(cigar_text: str) -> set[str]:
    sides: set[str] = set()
    ops: list[tuple[str, int]] = []
    number = ""
    for char in cigar_text:
        if char.isdigit():
            number += char
            continue
        if number and char in "MIDNSHP=X":
            ops.append((char, int(number)))
            number = ""
    if not ops:
        return sides
    if ops[0][0] in {"S", "H"} and ops[0][1] > 0:
        sides.add("left")
    if ops[-1][0] in {"S", "H"} and ops[-1][1] > 0:
        sides.add("right")
    return sides


def _split_signatures(read) -> list[Signature]:
    if not (read.has_tag("SA") or read.is_supplementary):
        return []

    read_id = read.query_name
    sa_tag = read.get_tag("SA") if read.has_tag("SA") else None
    is_supp = read.is_supplementary
    local_orientation = "REV" if read.is_reverse else "FWD"

    sa_items = _sa_records(read)
    local_hint = "UNK"
    for sa_chrom, sa_pos, sa_strand, _ in sa_items:
        hint = _split_svtype_hint(read, sa_chrom, sa_strand, sa_pos)
        if hint != "UNK":
            local_hint = hint
        if hint in {"INV", "BND"}:
            break

    start = max(0, read.reference_start)
    end = max(start + 1, (read.reference_end or read.reference_start + 1))
    clip_sides = _cigar_tuples_softclip_sides(read.cigartuples or [])
    # A read with SA but no softclip is not a true split (e.g. an overlapping
    # alignment SA); emitting breakends for it would create fake endpoints.
    if not clip_sides:
        return []

    out: list[Signature] = []

    # Primary record: local split breakend(s) + one split_mate per SA record.
    for side in ("left", "right"):
        if side not in clip_sides:
            continue
        pos = start if side == "left" else (end - 1)
        out.append(
            Signature(
                chrom=read.reference_name,
                start=pos,
                end=pos + 1,
                kind="split",
                svtype_hint=local_hint,
                mapq=float(read.mapping_quality),
                orientation=local_orientation,
                read_id=read_id,
                sa_tag=sa_tag,
                is_supplementary=is_supp,
                sa_index=-1,
                metadata={
                    "breakend_side": side,
                    "source_kind": "split",
                    "connectivity_hint": local_hint,
                    "local_endpoint_pos": pos,
                },
            )
        )

    emitted_local_sides: set[str] = set()
    for sa_idx, (sa_chrom, sa_pos, sa_strand, sa_cigar) in enumerate(sa_items):
        hint = _split_svtype_hint(read, sa_chrom, sa_strand, sa_pos)
        sa_orientation = "REV" if sa_strand == "-" else "FWD"
        sa_clip_sides = _cigar_string_softclip_sides(sa_cigar)
        # The mate's softclip side is complementary to the local side it connects to:
        #   mate right-clip -> local left breakend; mate left-clip -> local right breakend.
        if "right" in sa_clip_sides:
            local_side = "left"
        elif "left" in sa_clip_sides:
            local_side = "right"
        else:
            local_side = None

        # For same-chrom opposite-strand INV, the SA CIGAR soft-clip
        # complement already maps back to the real clipped side of the local
        # alignment. Flipping it again turns a valid right->right (or
        # left->left) connection into the opposite side and causes the
        # subsequent clip-side guard to discard the split_mate entirely.
        #
        # Keep the established non-INV/BND-side behaviour unchanged here;
        # BND mate geometry has already been independently validated.
        if (
            local_side is not None
            and hint != "INV"
            and (sa_strand == "-") != bool(read.is_reverse)
        ):
            local_side = "right" if local_side == "left" else "left"
        if len(sa_clip_sides) != 1:
            continue

        # A primary alignment has at most two real softclip breakends (left/right), so at
        # most one true mate per local side. Extra SA records mapping to the same local side
        # are spurious repeat/chimeric alignments; emitting a split_mate for each would
        # star-connect the single split to N mates and chain into giant cross-chrom events.
        # Also skip mates claiming a local side the read never actually clips.
        if local_side is None or local_side not in clip_sides:
            continue
        if local_side in emitted_local_sides:
            continue
        emitted_local_sides.add(local_side)

        ref_span = _cigar_ref_span(sa_cigar)
        if "right" in sa_clip_sides:
            mate_pos = max(0, sa_pos + ref_span - 1)
        elif "left" in sa_clip_sides:
            mate_pos = max(0, sa_pos)
        else:
            mate_pos = max(0, sa_pos)

        local_endpoint_pos = None
        if local_side == "left":
            local_endpoint_pos = start
        elif local_side == "right":
            local_endpoint_pos = end - 1

        out.append(
            Signature(
                chrom=sa_chrom,
                start=mate_pos,
                end=mate_pos + 1,
                kind="split_mate",
                svtype_hint=hint,
                mapq=float(read.mapping_quality),
                orientation=sa_orientation,
                read_id=read_id,
                sa_tag=sa_tag,
                is_supplementary=is_supp,
                sa_index=sa_idx,
                metadata={
                    "breakend_side": "mate",
                    "source_kind": "split_mate",
                    "connectivity_hint": hint,
                    "sa_index": sa_idx,
                    "mate_chrom": read.reference_name,
                    "mate_pos": start,
                    "mate_orientation": local_orientation,
                    "local_endpoint_side": local_side,
                    "local_endpoint_pos": local_endpoint_pos,
                },
            )
        )
    return out


def extract_alignment_signatures(
    bam_path: str,
    *,
    min_indel_len: int,
    min_softclip_len: int,
    min_mapq: int = 0,
    primary_contigs_only: bool = True,
) -> list[Signature]:
    signatures: list[Signature] = []
    with pysam.AlignmentFile(bam_path, "rb") as aln:
        for chrom in aln.references:
            if primary_contigs_only and not _is_primary_contig(chrom):
                continue
            for read in aln.fetch(chrom):
                if read.is_unmapped or read.is_secondary or read.is_duplicate:
                    continue
                if read.mapping_quality < min_mapq:
                    continue
                signatures.extend(_split_signatures(read))
                signatures.extend(_clip_signatures(read, min_softclip_len=min_softclip_len))
                signatures.extend(_indel_signatures(read, min_indel_len=min_indel_len))
    return signatures


def extract_depth_signatures(
    bam_path: str,
    *,
    bin_size: int,
    min_depth_shift: float,
    primary_contigs_only: bool = True,
) -> list[Signature]:
    signatures: list[Signature] = []
    with pysam.AlignmentFile(bam_path, "rb") as aln:
        for chrom, chrom_len in zip(aln.references, aln.lengths):
            if primary_contigs_only and not _is_primary_contig(chrom):
                continue
            depth_bins: list[tuple[int, int, float]] = []
            for start in range(0, chrom_len, bin_size):
                end = min(start + bin_size, chrom_len)
                cov = aln.count_coverage(chrom, start=start, stop=end, quality_threshold=0)
                depth = float(np.sum(np.array(cov), axis=0).mean()) if end > start else 0.0
                depth_bins.append((start, end, depth))

            for i in range(1, len(depth_bins) - 1):
                start, end, center = depth_bins[i]
                left = depth_bins[i - 1][2]
                right = depth_bins[i + 1][2]
                baseline = max(1.0, 0.5 * (left + right))
                shift = abs(center - 0.5 * (left + right)) / baseline
                if shift < min_depth_shift:
                    continue

                svtype_hint = "DEL" if center < 0.75 * baseline else "DUP"
                signatures.append(
                    Signature(
                        chrom=chrom,
                        start=start,
                        end=end,
                        kind="depth",
                        svtype_hint=svtype_hint,
                        depth_mean=center,
                        depth_shift=shift,
                        metadata={"left_depth": left, "right_depth": right},
                    )
                )
    return signatures


def extract_signatures(
    bam_path: str,
    *,
    min_indel_len: int,
    min_softclip_len: int,
    min_depth_shift: float,
    depth_bin_size: int,
    min_mapq: int = 0,
    primary_contigs_only: bool = True,
    include_depth_signatures: bool = False,
) -> list[Signature]:
    signatures = extract_alignment_signatures(
        bam_path,
        min_indel_len=min_indel_len,
        min_softclip_len=min_softclip_len,
        min_mapq=min_mapq,
        primary_contigs_only=primary_contigs_only,
    )
    if include_depth_signatures:
        signatures.extend(
            extract_depth_signatures(
                bam_path,
                bin_size=depth_bin_size,
                min_depth_shift=min_depth_shift,
                primary_contigs_only=primary_contigs_only,
            )
        )
    return signatures
