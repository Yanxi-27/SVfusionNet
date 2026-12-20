from __future__ import annotations

import os
import re
import resource
import shutil
import subprocess
import tempfile

import pysam

from .schema import Proposal

_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")

# best -> worst
_STATUS_RANK = {"refined": 4, "aligned_no_indel": 3, "align_failed": 2, "spoa_failed": 1, "no_reads": 0}


def _breakpoint_segment(read, ref_lo: int, ref_hi: int) -> str | None:
    """Read subsequence covering [ref_lo, ref_hi), INCLUDING terminal softclips whose
    anchor lies inside the interval — softclip bases carry the variant sequence."""
    cigar = read.cigartuples
    seq = read.query_sequence
    if not cigar or seq is None:
        return None

    ref_start = read.reference_start
    ref_end = read.reference_end
    left_clip = cigar[0][1] if cigar[0][0] == 4 else 0
    right_clip = cigar[-1][1] if len(cigar) > 1 and cigar[-1][0] == 4 else 0

    parts: list[str] = []
    if left_clip and ref_lo <= ref_start <= ref_hi:
        parts.append(seq[:left_clip])

    ref_pos = ref_start
    query_pos = 0
    for op, length in cigar:
        if op in (0, 7, 8):  # M/=/X
            op_start, op_end = ref_pos, ref_pos + length
            lo, hi = max(op_start, ref_lo), min(op_end, ref_hi)
            if lo < hi:
                q_off = query_pos + (lo - op_start)
                parts.append(seq[q_off : q_off + (hi - lo)])
            ref_pos = op_end
            query_pos += length
        elif op == 1:  # I
            if ref_lo <= ref_pos <= ref_hi:
                parts.append(seq[query_pos : query_pos + length])
            query_pos += length
        elif op in (2, 3):  # D/N
            ref_pos += length
        elif op == 4:  # S (terminal clips already handled above)
            query_pos += length
        # op == 5 (H): bases are not in query_sequence

    if right_clip and ref_end is not None and ref_lo <= (ref_end - 1) <= ref_hi:
        parts.append(seq[len(seq) - right_clip :])

    return "".join(parts) if parts else None


def _has_breakpoint_signature(read, pos: int, window: int) -> bool:
    """True if the read carries a variant signature (terminal softclip or indel) near pos."""
    cigar = read.cigartuples
    if not cigar:
        return False
    first_op, first_len = cigar[0]
    if first_op == 4 and first_len > 0 and abs(read.reference_start - pos) <= window:
        return True
    if read.reference_end is not None:
        last_op, last_len = cigar[-1]
        if last_op == 4 and last_len > 0 and abs((read.reference_end - 1) - pos) <= window:
            return True
    cursor = read.reference_start
    for op, length in cigar:
        if op in (0, 7, 8):
            cursor += length
        elif op == 1:
            if abs(cursor - pos) <= window:
                return True
        elif op in (2, 3):
            if abs(cursor - pos) <= window or abs(cursor + length - pos) <= window:
                return True
            cursor += length
    return False


def _is_supporting(read, pos: int, window: int, member_read_ids: set[str]) -> bool:
    if member_read_ids and read.query_name in member_read_ids:
        return True
    return _has_breakpoint_signature(read, pos, window)


def _parse_first_fasta_seq(text: str) -> str | None:
    seq: list[str] = []
    started = False
    for line in text.splitlines():
        if line.startswith(">"):
            if started:
                break
            started = True
            continue
        if started:
            seq.append(line.strip())
    return "".join(seq) if seq else None


def _child_preexec(memory_limit_gb: int, cpu_limit_s: int):
    """Return a POSIX pre-exec hook that limits only the assembler child.

    The parent pipeline is deliberately not limited.  RLIMIT_AS prevents one
    pathological event from reserving hundreds of GB, while RLIMIT_CPU is a
    second line of defence if the executable does not honour the wall timeout.
    """
    memory_bytes = max(1, int(memory_limit_gb)) * (1024**3)
    cpu_seconds = max(1, int(cpu_limit_s))

    def _limit_child() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 2))

    return _limit_child


def _run_spoa(
    segments: list[str],
    spoa_bin: str,
    workdir: str,
    timeout_s: int,
    memory_limit_gb: int,
    cpu_limit_s: int,
) -> str | None:
    if len(segments) < 2:
        return None
    fa_in = os.path.join(workdir, "spoa_in.fa")
    with open(fa_in, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments):
            f.write(f">s{i}\n{seg}\n")
    try:
        proc = subprocess.run(
            [spoa_bin, "-l", "0", "-r", "0", fa_in],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_child_preexec(memory_limit_gb, cpu_limit_s),
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0:
        return None
    return _parse_first_fasta_seq(proc.stdout)


def _largest_indel(cigar_str: str) -> tuple[str, int, int] | None:
    """Return (op, length, ref_bases_consumed_before_op) for the largest I/D in the CIGAR."""
    best: tuple[str, int, int] | None = None
    ref_consumed = 0
    for num, op in _CIGAR_RE.findall(cigar_str):
        n = int(num)
        if op in ("I", "D") and (best is None or n > best[1]):
            best = (op, n, ref_consumed)
        if op in ("M", "D", "N", "=", "X"):
            ref_consumed += n
    return best


def _align_and_refine(
    contig: str,
    ref_seq: str,
    ref_start: int,
    minimap2_bin: str,
    workdir: str,
    timeout_s: int,
    memory_limit_gb: int,
    cpu_limit_s: int,
) -> tuple[str, int | None]:
    """Align the contig to the local reference; return (status, refined_genomic_pos)."""
    ref_fa = os.path.join(workdir, "ref.fa")
    q_fa = os.path.join(workdir, "contig.fa")
    with open(ref_fa, "w", encoding="utf-8") as f:
        f.write(f">ref\n{ref_seq}\n")
    with open(q_fa, "w", encoding="utf-8") as f:
        f.write(f">contig\n{contig}\n")
    try:
        proc = subprocess.run(
            [minimap2_bin, "-a", "--eqx", ref_fa, q_fa],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_child_preexec(memory_limit_gb, cpu_limit_s),
        )
    except (subprocess.SubprocessError, OSError):
        return "align_failed", None
    if proc.returncode != 0:
        return "align_failed", None
    aligned = False
    for line in proc.stdout.splitlines():
        if line.startswith("@"):
            continue
        fields = line.split("\t")
        if len(fields) < 6 or int(fields[1]) & 4:
            continue
        aligned = True
        sam_pos = int(fields[3]) - 1
        best = _largest_indel(fields[5])
        if best is None:
            continue
        _op, _length, ref_offset = best
        return "refined", ref_start + sam_pos + ref_offset
    return ("aligned_no_indel", None) if aligned else ("align_failed", None)


def assemble_breakpoint(
    aln: pysam.AlignmentFile,
    fasta: pysam.FastaFile,
    chrom: str,
    pos: int,
    *,
    member_read_ids: set[str] | None = None,
    flank: int = 1000,
    sig_window: int = 200,
    min_reads: int = 3,
    min_seg_len: int = 100,
    max_reads_per_breakpoint: int = 64,
    max_total_bases: int = 250_000,
    max_segment_len: int = 5_000,
    max_reads_scanned: int = 5_000,
    spoa_bin: str = "spoa",
    minimap2_bin: str = "minimap2",
    timeout_s: int = 120,
    subprocess_memory_gb: int = 32,
    subprocess_cpu_s: int = 120,
    workdir: str | None = None,
) -> dict:
    """Assemble supporting reads around a breakpoint and refine its position.

    Only supporting reads are used (member_read_ids, or reads with a softclip/split/indel
    signature near `pos`); plain reference reads are excluded so the consensus reflects the
    variant, not the reference. Fail-safe: any failure returns a non-"refined" status.
    """
    tmp = workdir or tempfile.mkdtemp(prefix="asm_")
    cleanup = workdir is None
    member_read_ids = member_read_ids or set()
    try:
        lo = max(0, pos - flank)
        hi = pos + flank
        segments: list[str] = []
        n_total = 0
        n_support = 0
        for read in aln.fetch(chrom, lo, hi):
            if n_total >= max_reads_scanned:
                break
            if read.is_unmapped or read.is_secondary or read.is_duplicate:
                continue
            if read.query_sequence is None:
                continue
            n_total += 1
            if not _is_supporting(read, pos, sig_window, member_read_ids):
                continue
            n_support += 1
            seg = _breakpoint_segment(read, lo, hi)
            if not seg or len(seg) < min_seg_len:
                continue
            if len(seg) > max_segment_len:
                seg = seg[:max_segment_len]
            if len(segments) >= max_reads_per_breakpoint:
                break
            if sum(len(s) for s in segments) + len(seg) > max_total_bases:
                break
            segments.append(seg)

        base = {"n_reads": n_total, "n_support": n_support, "contig": None, "refined_pos": None}
        if len(segments) < min_reads:
            return {**base, "status": "no_reads"}

        contig = _run_spoa(
            segments,
            spoa_bin,
            tmp,
            timeout_s,
            subprocess_memory_gb,
            subprocess_cpu_s,
        )
        if not contig:
            return {**base, "status": "spoa_failed"}

        chrom_len = fasta.get_reference_length(chrom)
        rlo = max(0, pos - 2 * flank)
        rhi = min(chrom_len, pos + 2 * flank)
        ref_seq = fasta.fetch(chrom, rlo, rhi).upper()

        status, refined = _align_and_refine(
            contig,
            ref_seq,
            rlo,
            minimap2_bin,
            tmp,
            timeout_s,
            subprocess_memory_gb,
            subprocess_cpu_s,
        )
        return {**base, "status": status, "contig": contig, "refined_pos": refined}
    finally:
        if cleanup:
            shutil.rmtree(tmp, ignore_errors=True)


def is_triggered(proposal: Proposal) -> bool:
    """Step 4 trigger. Plain DEL/INS are never assembled (Tier1 types are handled by
    read-link); only complex/needs_assembly and DUP/INV/BND are."""
    if proposal.svtype_prior in {"DEL", "INS"}:
        return False
    if proposal.complex_event or proposal.needs_assembly:
        return True
    return proposal.svtype_prior in {"DUP", "INV", "BND"}


def assemble_proposal(aln: pysam.AlignmentFile, fasta: pysam.FastaFile, proposal: Proposal, **kwargs) -> dict:
    endpoints: list[tuple[str, int]] = [(proposal.chrom, proposal.start)]
    if proposal.mate_chrom is not None and proposal.mate_pos is not None:
        endpoints.append((proposal.mate_chrom, proposal.mate_pos))
    elif proposal.end > proposal.start + 1:
        endpoints.append((proposal.chrom, proposal.end))

    results = []
    for chrom, pos in endpoints:
        res = assemble_breakpoint(
            aln, fasta, chrom, pos, member_read_ids=set(proposal.member_read_ids), **kwargs
        )
        res["chrom"] = chrom
        res["pos"] = pos
        results.append(res)

    status = max((r["status"] for r in results), key=lambda s: _STATUS_RANK.get(s, -1))
    return {"status": status, "breakpoints": results}
