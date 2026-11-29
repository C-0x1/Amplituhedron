"""Square moves on plabic graphs."""

from __future__ import annotations

from typing import Any

from amplituhedron.core.types import Subset
from amplituhedron.positroids.plabic import PlabicGraph
from amplituhedron.positroids.plabic_faces import face_label_cluster, faces

__all__ = ["check_move_invariance", "move_orbit", "square_faces", "square_move"]
__features__ = ("R16",)


def square_faces(G: PlabicGraph) -> list[list[int]]:
    """Vertex lists of the interior four-sided faces with trivalent vertices of alternating colours."""
    out = []
    for face in faces(G):
        vs = [d[1] for d in face]
        if (
            len(face) == 4
            and all(not isinstance(v, tuple) and len(G.rot[v]) == 3 for v in vs)
            and all(G.color[vs[t]] != G.color[vs[(t + 1) % 4]] for t in range(4))
        ):
            out.append(vs)
    return out


def square_move(G: PlabicGraph, face: list[int]) -> PlabicGraph:
    """Return a new graph in which the four colours of a square face are exchanged."""
    H = G.copy()
    for v in face:
        H.color[v] = "b" if H.color[v] == "w" else "w"
    return H


def check_move_invariance(G: PlabicGraph) -> bool:
    """Every available square move preserves the trip permutation."""
    before = G.trip_permutation()
    return all(square_move(G, face).trip_permutation() == before for face in square_faces(G))


def move_orbit(G: PlabicGraph, f: Any, limit: int = 200) -> list[list[Subset]]:
    """Face-label clusters of the graphs reachable by square moves (breadth-first, at most ``limit``)."""
    start = tuple(face_label_cluster(G, f))
    seen = {start}
    queue = [G]
    while queue and len(seen) < limit:
        H = queue.pop(0)
        for face in square_faces(H):
            K = square_move(H, face)
            key = tuple(face_label_cluster(K, f))
            if key not in seen:
                seen.add(key)
                queue.append(K)
    return [list(key) for key in sorted(seen)]
