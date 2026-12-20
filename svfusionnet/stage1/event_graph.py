from __future__ import annotations

from collections import Counter, defaultdict

from .schema import Signature


def signature_stable_key(sig: Signature) -> tuple:
    return (sig.read_id, sig.kind, sig.chrom, sig.start, sig.end, sig.sa_index, sig.orientation)


def dedup_signatures(signatures: list[Signature]) -> list[Signature]:
    seen: set[tuple] = set()
    deduped: list[Signature] = []
    for sig in signatures:
        key = signature_stable_key(sig)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(sig)
    return deduped


def build_read_link_edges(clusters: list[list[Signature]], merge_distance: int) -> list[tuple[int, int]]:
    split_by_read: dict[str | None, list[tuple[int, Signature]]] = defaultdict(list)
    mate_by_read: dict[str | None, list[tuple[int, Signature]]] = defaultdict(list)

    for cluster_idx, cluster in enumerate(clusters):
        for sig in cluster:
            if sig.read_id is None:
                continue
            if sig.kind == "split":
                split_by_read[sig.read_id].append((cluster_idx, sig))
            elif sig.kind == "split_mate":
                mate_by_read[sig.read_id].append((cluster_idx, sig))

    # First collect read-level support for each possible local-endpoint -> remote
    # cluster link.  A local cluster may contain several reads, and blindly adding
    # every read-level edge turns one repetitive local endpoint into a cross-contig
    # hub.  Resolve that ambiguity at the cluster/side level before Union-Find.
    candidate_reads: dict[tuple[int, str, int], set[str]] = defaultdict(set)
    for read_id in set(split_by_read) & set(mate_by_read):
        for lci, lsplit in split_by_read[read_id]:
            local_side = lsplit.metadata.get("breakend_side")
            local_chrom = lsplit.chrom
            local_pos = lsplit.start
            if local_side is None:
                continue
            for mci, mate in mate_by_read[read_id]:
                # side match: the mate must target the same local breakend side
                if mate.metadata.get("local_endpoint_side") != local_side:
                    continue
                # chrom match: the mate must point back to this split's chromosome
                if mate.metadata.get("mate_chrom") != local_chrom:
                    continue
                # position match: the mate's recorded local endpoint must be near this split
                mate_local_pos = mate.metadata.get("local_endpoint_pos")
                if mate_local_pos is None:
                    continue
                if abs(local_pos - int(mate_local_pos)) > merge_distance:
                    continue
                if lci != mci:
                    candidate_reads[(lci, str(local_side), mci)].add(str(read_id))

    pair_reads: dict[tuple[int, int], set[str]] = defaultdict(set)
    edge_support: dict[tuple[int, int], int] = {}
    by_local_side: dict[tuple[int, str], dict[int, set[str]]] = defaultdict(dict)
    for (lci, local_side, mci), read_ids in candidate_reads.items():
        by_local_side[(lci, local_side)][mci] = read_ids
        pair_reads[(lci, mci)].update(read_ids)

    def add_edge(a: int, b: int, support: int) -> None:
        pair = (min(a, b), max(a, b))
        edge_support[pair] = max(edge_support.get(pair, 0), support)

    for (lci, _local_side), remote_support in by_local_side.items():
        ranked = sorted(
            remote_support.items(),
            key=lambda item: (len(item[1]), -item[0]),
            reverse=True,
        )
        if len(ranked) == 1:
            best_cluster, best_reads = ranked[0]
            reciprocal = bool(best_reads & pair_reads.get((best_cluster, lci), set()))
            if len(best_reads) >= 2 or reciprocal:
                add_edge(lci, best_cluster, len(best_reads))
            continue

        # Conflicting one-read SA mappings are common in repeats.  Do not create
        # any event edge unless one remote target has reproducible, clearly
        # dominant support.  This is deliberately conservative: an unresolved
        # breakend remains an independent candidate and can be handled by the
        # downstream assembly path instead of becoming a false giant component.
        best_cluster, best_reads = ranked[0]
        second_support = len(ranked[1][1])
        if len(best_reads) >= 2 and len(best_reads) >= 2 * max(1, second_support):
            add_edge(lci, best_cluster, len(best_reads))
    return sorted(edge_support, key=lambda pair: (-edge_support[pair], pair))


def _depth_compatible(depth_typ: str, point_hint: str) -> bool:
    if depth_typ == "DEL":
        return point_hint in {"DEL", "UNK", "BND"}
    if depth_typ == "DUP":
        return point_hint in {"UNK", "BND", "DUP"}
    return True


def build_depth_bridge_edges(
    clusters: list[list[Signature]],
    boundary_slack: int = 2000,
    min_read_support: int = 2,
) -> list[tuple[int, int]]:
    """Link a depth-anomalous region to breakpoints near its left/right boundary only.

    A DUP/DEL depth signature spans [start, end]; its real breakpoints are at the two
    boundaries. Connecting to every point inside the region would recreate a hub, so we
    only bridge to point clusters whose center lies within `boundary_slack` of start/end,
    that have >= `min_read_support` distinct reads, and are type-compatible.
    """
    from bisect import bisect_left, bisect_right

    hints: list[str] = []
    for cluster in clusters:
        c = Counter(s.svtype_hint for s in cluster if s.svtype_hint in {"DEL", "INS", "DUP", "INV", "BND"})
        hints.append(c.most_common(1)[0][0] if c else "UNK")

    point_by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ci, cluster in enumerate(clusters):
        if any(s.kind == "depth" for s in cluster):
            continue
        rids = {s.read_id for s in cluster if s.read_id is not None}
        if len(rids) < min_read_support:
            continue
        chrom = cluster[0].chrom
        center = min(s.start for s in cluster)
        point_by_chrom[chrom].append((center, ci))
    for chrom in point_by_chrom:
        point_by_chrom[chrom].sort()

    edges: set[tuple[int, int]] = set()
    for ci, cluster in enumerate(clusters):
        for ds in (s for s in cluster if s.kind == "depth"):
            pts = point_by_chrom.get(ds.chrom, [])
            if not pts:
                continue
            centers = [p[0] for p in pts]
            for boundary_pos in (ds.start, ds.end):
                lo = bisect_left(centers, boundary_pos - boundary_slack)
                hi = bisect_right(centers, boundary_pos + boundary_slack)
                for k in range(lo, hi):
                    cj = pts[k][1]
                    if cj == ci:
                        continue
                    if _depth_compatible(ds.svtype_hint, hints[cj]):
                        edges.add((ci, cj))
    return list(edges)


def union_find_components(
    n_clusters: int, edges: list[tuple[int, int]], max_component_clusters: int = 2,
) -> list[list[int]]:
    if n_clusters < 0 or max_component_clusters < 1:
        raise ValueError("Cluster count must be nonnegative and component limit positive")
    parent = list(range(n_clusters))
    size = [1] * n_clusters

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb or size[ra] + size[rb] > max_component_clusters:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    for a, b in edges:
        if not (0 <= a < n_clusters and 0 <= b < n_clusters):
            raise ValueError(f"Invalid cluster edge: {(a, b)}")
        union(a, b)

    components: dict[int, list[int]] = defaultdict(list)
    for i in range(n_clusters):
        components[find(i)].append(i)
    return list(components.values())
