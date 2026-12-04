import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rube.baseline import PursuitPolicy
from rube.scroll_saw_env import ScrollSawEnv
from rube.spectre import SPECTRE, corner_indices, curved_tile


def test_tile_matches_offkilter():
    p = curved_tile(0.3, 24)
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert abs(area - (3 + 3 * np.sqrt(3))) < 1e-9          # offkilter's TILE_AREA
    assert np.allclose(p[corner_indices(24)], SPECTRE)        # every edge ends on its vertex
    # The output of offkilter's own curved_tile(Curve::Arc, 0.3, 24), which starts at vertex 0.
    ref = np.loadtxt(Path(__file__).with_name("offkilter_curved_tile_arc_0.3_24.txt"))
    assert np.allclose(np.roll(p, -23, axis=0), ref, atol=1e-9)


def _tile_is_free(env) -> bool:
    """Flood from the tile's middle through uncut wood; free if it can't reach the blank's edge."""
    k = env._ws_kerf
    h, w = k.shape
    i0, j0 = np.round((np.zeros(2) - env._ws_origin) / env._ws_res).astype(int)
    seen = np.zeros_like(k)
    seen[j0, i0] = True
    q = deque([(j0, i0)])
    while q:
        j, i = q.popleft()
        if j in (0, h - 1) or i in (0, w - 1):
            return False
        for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
            if not seen[a, b] and not k[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return True


def test_baseline_frees_the_tile():
    env = ScrollSawEnv()
    obs, info = env.reset(seed=0)
    pol = PursuitPolicy(env.cfg)
    while True:
        obs, r, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            break
    assert info["freed"] and not info["broken"]
    assert info["covered"] > 0.99
    assert _tile_is_free(env)
