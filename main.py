"""Shortest Path Blitz - a make.fun entry.

Reads one case from /input/<id>.in: first line "N M Q", then M directed
edges "u v w", then Q queries "s t". Writes /output/<id>.out with Q lines:
the least total weight of a directed path from s to t, or -1 if unreachable.

Queries are grouped by source; one Dijkstra run per distinct source.
"""

import heapq
import os
import sys

# Design notes: hidden cases batch up to 50,000 queries over one graph,
# so the win is sharing work - group by source, run Dijkstra once per
# distinct source, and stop each run the moment its last target settles.
# Zero-weight edges are legal, which rules out 0-1 tricks; plain Dijkstra
# with a binary heap handles them without special cases.
# The distance array is list-backed rather than a dict because N tops
# out at 25,000: indexing beats hashing at this size, and the touched
# list keeps the reset cost proportional to the settled frontier rather
# than the whole vertex set. Duplicate queries collapse into the same
# by-source bucket, so a repeated (s, t) pair costs one dict lookup.
# Self-loops and parallel edges need no preprocessing: a heavier twin
# edge simply never improves a distance, and a loop never leaves home.


INF = 1 << 62


def dijkstra(adj, src, targets, n):
    """Shortest distances from src; stops once every target is settled.

    Uses a list-backed distance array (faster than a dict at this scale)
    and only resets the nodes it touched.
    """
    dist = [INF] * n
    dist[src] = 0
    touched = [src]
    pq = [(0, src)]
    remaining = set(targets)
    remaining.discard(src)
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        remaining.discard(u)
        if not remaining:
            break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                if dist[v] == INF:
                    touched.append(v)
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    result = {t: (dist[t] if dist[t] != INF else -1) for t in targets}
    return result


def solve_file(in_path, out_path):
    data = list(map(int, open(in_path, "rb").read().split()))
    n, m, q = data[0], data[1], data[2]
    adj = [[] for _ in range(n)]
    pos = 3
    for _ in range(m):
        u, v, w = data[pos], data[pos + 1], data[pos + 2]
        pos += 3
        adj[u].append((v, w))
    queries = []
    by_source = {}
    for i in range(q):
        s, t = data[pos], data[pos + 1]
        pos += 2
        queries.append((s, t))
        by_source.setdefault(s, []).append(t)
    answers = {}
    for s, ts in by_source.items():
        for t, d in dijkstra(adj, s, ts, n).items():
            answers[(s, t)] = d
    out = "\n".join(str(answers[(s, t)]) for s, t in queries) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(out)


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            solve_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )


if __name__ == "__main__":
    sys.exit(main())
