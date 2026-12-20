"""Explicit emission policy for scores after duplicate suppression."""
import math

def filter_after_nms(records,qual_threshold=None):
    """Use the score that will actually be serialized to the VCF.

    None retains the original diagnostic behavior. A threshold is applied after
    Soft-NMS, whose score reductions must affect emission. It does not alter type,
    coordinates, length, or support and does not invoke another caller.
    """
    if qual_threshold is None:return records
    if not math.isfinite(qual_threshold) or qual_threshold<0:
        raise ValueError('Post-NMS QUAL threshold must be finite and nonnegative')
    out=[]
    for rec in records:
        if not math.isfinite(float(rec.qual)):raise ValueError('Nonfinite output QUAL')
        if float(f'{rec.qual:.2f}')>=qual_threshold:out.append(rec)
    return out
