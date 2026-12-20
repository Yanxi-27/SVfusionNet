import collections,re
from pathlib import Path
import pysam
from svfusionnet.data.vcf_utils import write_vcf
def reciprocal_vcf(records, path, reference, sample):
    """Sort BOTH ends after expansion and validate breakend reciprocity."""
    path = Path(path)
    raw = Path(str(path) + '.before_sort.vcf')
    if path.exists() or raw.exists():
        raise RuntimeError('No VCF overwrite')
    write_vcf(records, str(raw), reference_fasta=reference, sample_name=sample)
    with pysam.FastaFile(reference) as fa:
        order = {c: i for i, c in enumerate(fa.references)}
    with pysam.VariantFile(str(raw)) as f:
        header = f.header.copy()
        items = [r.copy() for r in f]
    items.sort(key=lambda r: (order[r.chrom], r.start, r.id or ''))
    with pysam.VariantFile(str(path), 'w', header=header) as f:
        for r in items:
            f.write(r)
    mates = {r.id: r for r in items if r.info.get('SVTYPE') == 'BND'}
    for rid, r in mates.items():
        mid = r.info['MATEID']
        mid = mid[0] if isinstance(mid, tuple) else mid
        if mid not in mates:
            raise RuntimeError('Missing BND mate')
        mate = mates[mid]
        back = mate.info['MATEID']
        back = back[0] if isinstance(back, tuple) else back
        a = r.alts[0]
        b = mate.alts[0]
        ma = re.search('[\\[\\]]([^:\\[\\]]+):(\\d+)[\\[\\]]', a)
        mb = re.search('[\\[\\]]([^:\\[\\]]+):(\\d+)[\\[\\]]', b)
        if not ma or not mb or back != rid:
            raise RuntimeError('Invalid reciprocal BND IDs / ALT')
        if (ma.group(1), int(ma.group(2)) - 1) != (mate.chrom, mate.start) or (mb.group(1), int(mb.group(2)) - 1) != (r.chrom, r.start):
            raise RuntimeError('BND endpoints not reciprocal')
        if (not a.startswith(('[', ']'))) != (']' in b) or (']' in a) != (not b.startswith(('[', ']'))):
            raise RuntimeError('BND retained sides not reciprocal')
    expected = collections.Counter((r.svtype for r in records))
    actual = collections.Counter((str(r.info.get('SVTYPE')) for r in items))
    for typ, n in expected.items():
        if actual[typ] != n * (2 if typ == 'BND' else 1):
            raise RuntimeError('VCF type conservation failed')
    return {'record_type_counts': dict(actual), 'event_type_counts': dict(expected), 'BND_reciprocal_pairs_checked': len(mates) // 2, 'coordinate_sorted': True, 'original_unsorted_VCF_preserved': str(raw)}
