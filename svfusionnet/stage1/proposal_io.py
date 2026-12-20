from __future__ import annotations

import json
from pathlib import Path

from .schema import Proposal, SCHEMA_VERSION


def save_proposals_jsonl(proposals: list[Proposal], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for proposal in proposals:
            f.write(json.dumps(proposal.to_dict(), ensure_ascii=False) + "\n")


def proposal_from_dict(item: dict) -> Proposal:
    item = dict(item)
    version = item.get("schema_version")
    if version is None or int(version) < 2:
        raise ValueError("stale proposal record (schema_version < 2); regenerate with Step 2")
    if int(version) > SCHEMA_VERSION:
        raise ValueError(f"proposal schema_version={version} is newer than supported {SCHEMA_VERSION}")
    item["breakpoint_interval"] = tuple(item.get("breakpoint_interval", (item["start"], item["end"])))
    item["evidence_sources"] = list(item.get("evidence_sources", []))
    item["evidence"] = dict(item.get("evidence", {}))
    item["member_read_ids"] = list(item.get("member_read_ids", []))
    item["assembly"] = dict(item.get("assembly", {}))
    item["label_detail"] = dict(item.get("label_detail", {}))
    return Proposal(**item)


def load_proposals_jsonl(path: str) -> list[Proposal]:
    proposals: list[Proposal] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            proposals.append(proposal_from_dict(json.loads(line)))
    return proposals
