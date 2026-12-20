from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 3


@dataclass
class Signature:
    chrom: str
    start: int
    end: int
    kind: str
    svtype_hint: str = "UNK"
    support: float = 1.0
    mapq: float = 0.0
    orientation: str = "."
    depth_mean: float = 0.0
    depth_shift: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    read_id: str | None = None
    sa_tag: str | None = None
    is_supplementary: bool = False
    sa_index: int = -1

    @property
    def center(self) -> int:
        return (self.start + self.end) // 2


@dataclass
class Proposal:
    proposal_id: str
    chrom: str
    start: int
    end: int
    breakpoint_interval: tuple[int, int]
    svtype_prior: str
    support_count: int
    support_fraction: float
    depth_shift: float
    clip_count: int
    split_count: int
    indel_count: int
    orientation_pattern: str
    mapq_mean: float
    evidence_sources: list[str]
    confidence_score: float
    uncertainty_score: float
    evidence: dict[str, float] = field(default_factory=dict)
    member_read_ids: list[str] = field(default_factory=list)
    mate_chrom: str | None = None
    mate_pos: int | None = None
    mate_orientation: str | None = None
    complex_event: bool = False
    needs_assembly: bool = False
    schema_version: int = SCHEMA_VERSION
    assembly: dict[str, Any] = field(default_factory=dict)
    # Step 5/6: training labels (filled in Step 6; None/0.0 outside training)
    label: str | None = None
    label_weight: float = 0.0
    label_source: str | None = None
    label_detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        item = asdict(self)
        item["evidence_sources"] = list(self.evidence_sources)
        item["breakpoint_interval"] = list(self.breakpoint_interval)
        # Stamp the CURRENT serialized format: a record loaded as v2 is re-emitted as v3
        # (the dataclass now has the v3 fields), so the written version must not echo the
        # source record's version.
        item["schema_version"] = SCHEMA_VERSION
        return item
