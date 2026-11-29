"""Faces and face labels of plabic graphs."""

from __future__ import annotations

from typing import Any

from amplituhedron.core.types import Subset
from amplituhedron.positroids.affine import as_affine
from amplituhedron.positroids.plabic import Dart, PlabicGraph

__all__ = ["boundary_face_labels", "face_label_cluster", "face_labels", "faces"]


def faces(G: PlabicGraph) -> list[list[Dart]]:
    """Interior faces as lists of darts ``(edge, from, to)``; each face lies to the left of its darts."""
    seen: set[tuple[int, Any]] = set()
    out: list[list[Dart]] = []
    for e, (a, b) in G.ends.items():
        for u, w in ((a, b), (b, a)):
            if (e, u) in seen:
                continue
            face: list[Dart] = []
            d: Dart = (e, u, w)
            while (d[0], d[1]) not in seen:
                seen.add((d[0], d[1]))
                face.append(d)
                r = G.rot[d[2]]
                e2 = r[(r.index(d[0]) - 1) % len(r)]
                d = (e2, d[2], G.other(e2, d[2]))
            out.append(face)
    outer = (G.cycle[0], ("b", 1))
    return [f for f in out if all((d[0], d[1]) != outer for d in f)]


def face_labels(G: PlabicGraph, f: Any) -> list[Subset]:
    """Target labels of the faces, in the order of :func:`faces`.

    A face carries the label ``j`` when it lies to the left of the trip ending at ``j``; coloops
    label every face and loops label none.  For a reduced graph every label is a ``k``-subset.

    References
    ----------
    [Postnikov2006], [Scott2006]
    """
    cell = as_affine(f)
    all_faces = faces(G)
    fid = {(d[0], d[1]): t for t, face in enumerate(all_faces) for d in face}
    labels: list[set[int]] = [set() for _ in all_faces]
    coloops = set(cell.coloops())
    for i in range(1, G.n + 1):
        j, path = G.trip(i)
        if j == i:
            if i in coloops:
                for L in labels:
                    L.add(i)
            continue
        used = {p[0] for p in path}
        left = {fid[(e, u)] for (e, u, _w) in path if (e, u) in fid}
        stack = list(left)
        while stack:
            t = stack.pop()
            for e, _u, w in all_faces[t]:
                if e in used:
                    continue
                o = fid.get((e, w))
                if o is not None and o not in left:
                    left.add(o)
                    stack.append(o)
        for t in left:
            labels[t].add(j)
    return [tuple(sorted(L)) for L in labels]


def boundary_face_labels(G: PlabicGraph, f: Any) -> set[Subset]:
    """Labels of the faces that touch the boundary circle (the Grassmann necklace)."""
    labels = face_labels(G, f)
    return {labels[t] for t, face in enumerate(faces(G)) if any(e in G.cycle for (e, _u, _w) in face)}


def face_label_cluster(G: PlabicGraph, f: Any) -> list[Subset]:
    """The sorted list of distinct face labels (a cluster of Pluecker coordinates for the top cell)."""
    return sorted(set(face_labels(G, f)))
