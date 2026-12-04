"""Curved spectre tile geometry.

Ported from jcrigby/offkilter `crates/ok-sketch/src/spectre.rs`
(`SPECTRE` vertices and `curved_tile` with `Curve::Arc`): the 14-vertex
tile with unit edges, each edge replaced by a circular arc whose apex
stands `bulge` edge lengths off the straight edge, the side alternating
from edge to edge so the curved tiles still tile.
"""

from __future__ import annotations

import numpy as np

S3 = np.sqrt(3.0) / 2.0  # 0.866...

# The tile with unit edges, counter-clockwise (same order as offkilter).
SPECTRE = np.array(
    [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.5, -S3),
        (1.5 + S3, 0.5 - S3),
        (1.5 + S3, 1.5 - S3),
        (2.5 + S3, 1.5 - S3),
        (3.0 + S3, 1.5),
        (3.0, 2.0),
        (3.0 - S3, 1.5),
        (2.5 - S3, 1.5 + S3),
        (1.5 - S3, 1.5 + S3),
        (0.5 - S3, 1.5 + S3),
        (-S3, 1.5),
        (0.0, 1.0),
    ]
)


def _perp(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]])


def curved_tile(bulge: float = 0.3, per_edge: int = 24) -> np.ndarray:
    """Closed outline with unit edges, CCW, `per_edge` points per edge.

    Returns an (N, 2) array; the first point is not repeated at the end.
    The first point returned is the end of edge 0 (vertex 0), matching
    offkilter's ordering.
    """
    out = []
    sign = 1.0
    for i in range(14):
        a = SPECTRE[(i + 13) % 14]
        b = SPECTRE[i]
        v = b - a
        if abs(bulge) < 1e-9:
            for k in range(1, per_edge + 1):
                out.append(a + v * (k / per_edge))
        else:
            radius = (0.25 + bulge * bulge) / (2.0 * bulge)
            centre = (a + b) * 0.5 - _perp(v) * (sign * (radius - bulge))
            apex = (a + b) * 0.5 + _perp(v) * (sign * bulge)
            a0 = np.arctan2(*(a - centre)[::-1])
            half = np.arctan2(*(apex - centre)[::-1]) - a0
            half = (half + np.pi) % (2 * np.pi) - np.pi
            sweep = 2.0 * half
            for k in range(1, per_edge + 1):
                t = k / per_edge
                ang = a0 + sweep * t
                out.append(centre + radius * np.array([np.cos(ang), np.sin(ang)]))
        sign = -sign
    return np.array(out)


def tile_outline(edge_mm: float = 9.0, bulge: float = 0.3, per_edge: int = 24) -> np.ndarray:
    """The curved tile in millimetres, centred on its centroid."""
    pts = curved_tile(bulge, per_edge) * edge_mm
    return pts - pts.mean(axis=0)


def corner_indices(per_edge: int = 24) -> np.ndarray:
    """Indices into `curved_tile` output of the 14 tile vertices."""
    return np.arange(14) * per_edge + (per_edge - 1)
