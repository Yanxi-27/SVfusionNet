import ast,collections,copy,hashlib,json,math,statistics,time,typing
from pathlib import Path
import numpy as np
import svfusionnet.data.feature_builder as fb
class Withheld(Exception):pass
current_target=None
def rec(read, chrom):
    return dict(read_id=str(read.query_name), chrom=chrom, reference_start=int(read.reference_start), reference_end=int(read.reference_end or read.reference_start), flag=int(read.flag), MAPQ=int(read.mapping_quality), CIGAR=[list(x) for x in read.cigartuples or []], SA=str(read.get_tag('SA')) if read.has_tag('SA') else None)

def indels(read):
    p = int(read.reference_start)
    out = []
    for op, n in read.cigartuples or []:
        if op in (1, 2) and n >= 30:
            out.append((abs(p - current_target['start']), p, p + n if op == 2 else p, n, op))
        if op in (0, 2, 3, 7, 8):
            p += n
    return out

def ordered(window):
    rr = []
    for read in window:
        if read.is_unmapped or read.is_secondary or read.is_duplicate or (read.mapping_quality < 5):
            continue
        c = read.cigartuples or []
        score = read.mapping_quality + 30 * bool(c and (c[0][0] == 4 or c[-1][0] == 4)) + 20 * bool(read.has_tag('SA') or read.is_supplementary) + 50 * any((op in (1, 2) and n >= 30 for op, n in c))
        rr.append((score, read))
    return [read for _, read in sorted(rr, key=lambda x: x[0], reverse=True)]

class BoundedBAM:

    def __init__(self, bam):
        self.bam = bam
        self.references = bam.references
        self.cache = {}
        self.windows = []
        self.coverage_cache = {}

    def get_reference_length(self, ch):
        return self.bam.get_reference_length(ch)

    def fetch(self, ch, lo, hi):
        key = (ch, int(lo), int(hi))
        if key not in self.cache:
            assert hi - lo <= 2048
            rows = []
            for read in self.bam.fetch(ch, lo, hi):
                if len(rows) >= 4000:
                    raise Withheld('endpoint_alignment_cap4000')
                rows.append(read)
            self.cache[key] = rows
            self.windows.append(dict(chrom=ch, start=lo, end=hi, all_alignment_records=len(rows), complete_untruncated=True))
        return iter(self.cache[key])

    def count_coverage(self, ch, *, start, stop, quality_threshold=0):
        assert 0 < stop - start <= 16384 and quality_threshold == 0
        key = (ch, int(start), int(stop), int(quality_threshold))
        if key not in self.coverage_cache:
            n = 0
            for _ in self.bam.fetch(ch, start, stop):
                n += 1
                if n > 4000:
                    raise Withheld('original_coverage_block_alignment_cap4000')
            cov = self.bam.count_coverage(ch, start=start, stop=stop, quality_threshold=quality_threshold)
            assert len(cov) == 4 and all((len(x) == stop - start for x in cov))
            self.coverage_cache[key] = cov
            self.windows.append(dict(role='original_builder_16kb_exact_coverage_cache', chrom=ch, start=start, end=stop, all_alignment_records=n, complete_untruncated=True, not_event_inventory=True))
        return self.coverage_cache[key]

class RecordedBuilder(fb.FeatureBuilder):

    def __init__(self, cfg):
        super().__init__(cfg)
        self.selected = {}
        self.event_count = 0

    def _extract_exact_evidence(self, *args, **kw):
        events = super()._extract_exact_evidence(*args, **kw)
        self.event_count += len(events)
        if self.event_count > 2000:
            raise Withheld('new_proposal_exact_event_cap2000')
        return events

    def _build_read_features(self, aln, chrom, start, end, *, anchor=None, slot=0, window_reads=None):
        x = super()._build_read_features(aln, chrom, start, end, anchor=anchor, slot=slot, window_reads=window_reads)
        rr = ordered(window_reads)[:64]
        self.selected[slot] = [dict(record=rec(read, chrom), query_sequence_SHA256=hashlib.sha256((read.query_sequence or '').encode()).hexdigest(), query_length=read.query_length, nearest_indel_candidates=[list(z) for z in indels(read)]) for read in rr]
        assert int((x[:64, 21] == 1).sum()) == len(rr)
        for i, read in enumerate(rr):
            ev = []
            p = int(read.reference_start)
            for op, n in read.cigartuples or []:
                if op in (1, 2) and n >= 30:
                    ev.append((abs(p - anchor), p, p + n if op == 2 else p, n, op))
                if op in (0, 2, 3, 7, 8):
                    p += n
            if ev:
                _, left, right, n, op = min(ev)
                expected = np.asarray([(left - anchor) / 500.0, (right - anchor) / 500.0, math.log1p(n), -1.0 if op == 2 else 1.0], dtype=np.float32)
                assert np.allclose(x[i, 14:18], expected, rtol=1e-06, atol=1e-06)
            assert abs(float(x[i, 3]) - min(1.0, read.mapping_quality / 60.0)) < 1e-06 and x[i, 20] == slot
        return x
