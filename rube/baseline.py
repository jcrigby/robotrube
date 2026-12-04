"""A hand-written baseline that only looks at the camera.

Pure pursuit on the printed line: find uncut line pixels on a ring a
couple of millimetres from the blade, aim at the one nearest straight
ahead, and turn the workpiece to curve the cut toward it. When the line
ahead bends further than the blade can follow, stop feeding and pivot
in place until it is in front again, the way most people first take a
sharp corner on a scroll saw. It knows two facts about the blade, as a
person learns them at the saw: the tightest curve it will cut while
feeding, and how fast it can be spun in a pivot.
"""

from __future__ import annotations

import numpy as np

from .scroll_saw_env import SawConfig


class PursuitPolicy:
    def __init__(self, cfg: SawConfig, lookahead: float = 0.8, pivot_deg: float = 25.0,
                 feed: float = 0.7, slow_feed: float = 0.25,
                 r_min: float = 2.5, pivot_rate_deg: float = 70.0):
        self.cfg = cfg
        self.L = lookahead
        self.pivot = np.radians(pivot_deg)
        self.feed = feed
        self.slow_feed = slow_feed
        self.r_min = r_min                  # what the blade can turn, learned at the saw
        self.pivot_rate_deg = pivot_rate_deg
        n = cfg.cam_px
        k = (np.arange(n) - (n - 1) / 2) * cfg.cam_mm_per_px
        gx, gy = np.meshgrid(k, -k)
        self.gx, self.gy = gx, gy
        self.r = np.hypot(gx, gy)
        self.ang = np.arctan2(gx, gy)  # 0 = straight ahead, + = to the right
        self.pivoting = False
        self.w_prev = 0.0

    def target_angle(self, img: np.ndarray, ring: float, halfwidth: float, cone: float):
        line = (img[..., 0] > 50) & (img[..., 0] < 150)
        m = line & (np.abs(self.r - ring) < halfwidth) & (np.abs(self.ang) < cone)
        if not m.any():
            return None
        a = self.ang[m]
        # pick the line pixels nearest straight ahead; average that cluster
        best = a[np.argmin(np.abs(a))]
        return float(np.mean(a[np.abs(a - best) < np.radians(12)]))

    def __call__(self, obs) -> np.ndarray:
        img = obs["camera"]
        cfg = self.cfg
        wmax = np.radians(cfg.omega_max_deg)
        alpha = self.target_angle(img, self.L, 0.35, np.radians(110))
        if alpha is None:
            # Lost the line ahead: look closer in, wider.
            alpha = self.target_angle(img, 0.9, 0.35, np.radians(150))
        if alpha is None:
            return np.array([2 * 0.15 - 1, 0.0])
        # Positive alpha = line is to the right; turning right is negative
        # heading change in the workpiece frame used by the env.
        if self.pivoting:
            if abs(alpha) < np.radians(8):
                self.pivoting = False
        elif abs(alpha) > self.pivot:
            self.pivoting = True
        if self.pivoting:
            # Turn no faster than the kerf can come round in a pivot.
            rate = min(np.radians(self.pivot_rate_deg), abs(alpha) * 3 + np.radians(10))
            return np.array([-1.0, -np.sign(alpha) * rate / wmax])
        feed = self.feed if abs(alpha) < np.radians(15) else self.slow_feed
        v = feed * cfg.v_max
        kappa = 2 * np.sin(alpha) / self.L  # pure pursuit curvature
        # Never ask the blade for a tighter curve than it can cut.
        kappa = np.clip(kappa, -0.9 / self.r_min, 0.9 / self.r_min)
        w = -kappa * v / wmax
        # The line in a 0.25 mm/px image jumps a pixel at a time; smooth
        # the steering so the workpiece is not jiggled against the blade.
        w = 0.5 * self.w_prev + 0.5 * w
        self.w_prev = w
        return np.array([2 * feed - 1, float(np.clip(w, -1, 1))])


class RandomPolicy:
    def __init__(self, rng):
        self.rng = rng

    def __call__(self, obs):
        return self.rng.uniform(-1, 1, size=2)
