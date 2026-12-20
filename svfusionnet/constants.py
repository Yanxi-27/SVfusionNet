LABELS = ["DEL", "INS", "DUP", "INV", "BND", "NONE"]
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}
IDX_TO_LABEL = {i: label for label, i in LABEL_TO_IDX.items()}
POSITIVE_LABELS = tuple(label for label in LABELS if label != "NONE")

PRESENCE_LABELS = ["NONE", "SV"]
PRESENCE_TO_IDX = {label: i for i, label in enumerate(PRESENCE_LABELS)}
IDX_TO_PRESENCE = {i: label for label, i in PRESENCE_TO_IDX.items()}

GROUP_LABELS = ["NONE", "INDEL_LIKE", "REARRANGEMENT_LIKE"]
GROUP_TO_IDX = {label: i for i, label in enumerate(GROUP_LABELS)}
IDX_TO_GROUP = {i: label for label, i in GROUP_TO_IDX.items()}

GT_LABELS = ["UNK", "0/0", "0/1", "1/1"]
GT_TO_IDX = {label: i for i, label in enumerate(GT_LABELS)}
IDX_TO_GT = {i: label for label, i in GT_TO_IDX.items()}

BP_BIN_COUNT = 50
BP_BIN_HALF_RANGE = 500    # symmetric range in bp
BP_BIN_SIZE = 20           # bp per bin

LEN_BIN_COUNT = 30         # log-scale bins covering [50, 1,000,000] bp
LEN_BIN_MIN = 50           # minimum SV length
# Upper bound must cover the real candidate domain. Stage 3 detects depth events from 1 kb
# upward and the size guard only rejects single-chrom components above 1 Mb, so DUP / large
# DEL candidates routinely exceed 50 kb. At LEN_BIN_MAX = 50,000 every event longer than that
# clamped into the last bin and decoded back as ~48 kb — the length head could not represent
# large events at all.
LEN_BIN_MAX = 1000000      # maximum SV length

COVERAGE_FEATURE_DIM = 20

PER_READ_DIM = 22          # features per read
MAX_READS = 128            # max reads per candidate window
PER_POS_DIM = 18           # features per genomic position (no GC/entropy)
POS_RESOLUTION = 1024      # 2048bp / 2bp = 1024 positions
PATCH_STRIDE = 8           # Conv1d stride for position embedding → 128 tokens
USE_V7_FEATURES = True     # True=v7 features, False=v6 pileup image


def label_to_presence(label: str) -> str:
    return "NONE" if label == "NONE" else "SV"


def label_to_group(label: str) -> str:
    if label == "NONE":
        return "NONE"
    if label in {"DEL", "INS"}:
        return "INDEL_LIKE"
    return "REARRANGEMENT_LIKE"


def fine_index_to_presence_index(index: int) -> int:
    label = IDX_TO_LABEL[int(index)]
    return PRESENCE_TO_IDX[label_to_presence(label)]


def fine_index_to_group_index(index: int) -> int:
    label = IDX_TO_LABEL[int(index)]
    return GROUP_TO_IDX[label_to_group(label)]


def bp_to_bin(delta_bp: float) -> int:
    """Convert a delta-breakpoint value (bp) to bin index [0, BP_BIN_COUNT)."""
    return max(0, min(BP_BIN_COUNT - 1,
               int((delta_bp + BP_BIN_HALF_RANGE) / BP_BIN_SIZE)))


def bin_to_bp(bin_idx: int) -> float:
    """Convert bin index back to delta-breakpoint (bp)."""
    return float(bin_idx * BP_BIN_SIZE - BP_BIN_HALF_RANGE + BP_BIN_SIZE / 2)


def len_to_bin(svlen: float) -> int:
    """Convert SV length (bp) to bin index using log-scale bins."""
    import numpy as np
    svlen = max(1.0, abs(float(svlen)))
    log_min = np.log(float(LEN_BIN_MIN))
    log_max = np.log(float(LEN_BIN_MAX))
    log_val = np.log(svlen)
    frac = (log_val - log_min) / max(1e-8, log_max - log_min)
    return max(0, min(LEN_BIN_COUNT - 1, int(frac * LEN_BIN_COUNT)))


def bin_to_len(bin_idx: int) -> float:
    """Convert bin index back to SV length (bp)."""
    import numpy as np
    log_min = np.log(float(LEN_BIN_MIN))
    log_max = np.log(float(LEN_BIN_MAX))
    frac = (float(bin_idx) + 0.5) / LEN_BIN_COUNT
    log_val = log_min + frac * (log_max - log_min)
    return float(np.exp(log_val))


# VCF mandatory columns in this project.
VCF_INFO_FIELDS = ["SVTYPE", "END", "SVLEN", "SUPPORT", "AF"]
