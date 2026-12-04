"""A 2-D scroll saw simulator as a Gymnasium environment.

The blade is fixed in the world, at the origin, cutting toward +y. Rube
holds the workpiece (a blank with a paper pattern glued on top) and can
only do two things to it, like a person at the saw:

* push it into the blade (feed), and
* rotate it about the blade.

The blade can only advance along the direction its teeth face, so the
kerf behaves like a unicycle in the workpiece's frame: no sideways
moves. Turning tighter than the blade allows twists it; turning in place
("pivoting") is allowed if the feed is almost stopped, but the blade's
width sweeps a small round hole there, which bites into the piece at a
sharp corner. Turning the workpiece faster than the kerf can follow
twists the blade, and enough twist snaps it.

Units: millimetres, seconds, radians.

Observation (default ``obs_mode="camera"``): a top-down greyscale camera
patch centred on the blade and turned so the blade cuts "up" in the
image, showing the printed line (grey) and the kerf already cut
(black), plus the last feed and turn rates. Nothing else: the policy is
told only to trace the design on the paper.

``obs_mode="state"`` gives privileged look-ahead points of the line in
the blade's frame instead, for fast RL experiments.

Reward: length of line newly followed (kerf centre within 0.3 mm of
it, so cutting across a corner earns nothing for the part skipped), minus squared error from the line,
minus extra for pivot time and blade load; a broken blade or wandering
off the line ends the episode with a penalty; cutting all the way round
until the kerf meets its own start frees the tile and ends it with a
bonus.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .spectre import tile_outline


@dataclass
class SawConfig:
    # Pattern
    edge_mm: float = 9.0          # spectre edge (offkilter spectre-box: 9 mm)
    bulge: float = 0.3            # arc sagitta, edge lengths (spectre-box: 0.3)
    line_width: float = 0.35      # printed line width
    # Blade (#5 skip-tooth class scroll saw blade)
    kerf: float = 0.45            # cut width while feeding
    blade_width: float = 1.4      # front-to-back; pivoting sweeps a hole this wide
    r_min: float = 2.5            # tightest radius turned without twisting the blade
    lead_angle_deg: float = 2.0   # blade drift: cuts this far off where it points
    # Rube's limits
    v_max: float = 6.0            # feed, mm/s, in ~12 mm hardwood
    omega_max_deg: float = 120.0  # rotation rate of the workpiece, deg/s
    v_pivot: float = 0.3          # below this feed, rotating counts as pivoting
    # Disturbances
    wander_std_deg: float = 1.5   # grain etc, heading noise per sqrt(s), grows with feed
    # Blade load
    load_break: float = 4.0       # load that snaps the blade (load = 4 at twist_break_deg)
    twist_break_deg: float = 20.0 # blade twist that snaps it
    pivot_rate_deg: float = 90.0  # how fast the kerf direction can come round in a pivot
    follow_gain: float = 8.0      # how hard the kerf follows the teeth when it can
    # Sim
    dt: float = 0.05
    max_time: float = 240.0
    off_line_limit: float = 3.0
    cover_tol: float = 0.3        # line counts as followed where the kerf centre passed this close   # episode ends if the kerf wanders this far off
    # Camera
    cam_px: int = 48
    cam_mm_per_px: float = 0.25   # 12 mm field of view
    # Reward weights
    w_progress: float = 1.0
    w_error: float = 2.0          # per (error / 0.25 mm)^2 per second
    w_pivot: float = 0.2          # per second of pivoting
    w_load: float = 0.5           # per unit load per second
    break_penalty: float = 50.0
    finish_bonus: float = 50.0
    obs_mode: str = "camera"
    lookahead: tuple = field(default_factory=lambda: (0.5, 1.0, 2.0, 3.0, 4.0, 6.0))


class ScrollSawEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: SawConfig | None = None, render_mode: str | None = None):
        self.cfg = c = config or SawConfig()
        self.render_mode = render_mode
        self.line = tile_outline(c.edge_mm, c.bulge, per_edge=24)
        seg = np.roll(self.line, -1, axis=0) - self.line
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.seg = seg
        self.s_at = np.concatenate([[0.0], np.cumsum(self.seg_len)])  # arc length at each point
        self.perimeter = self.s_at[-1]
        # The line, sampled every ~0.1 mm, for scoring how much of it the
        # kerf has actually followed (cutting across a corner skips some).
        self.samples = self._points_at(np.arange(0, self.perimeter, 0.1))
        self.sample_len = self.perimeter / len(self.samples)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        if c.obs_mode == "camera":
            self.observation_space = spaces.Dict(
                {
                    "camera": spaces.Box(0, 255, shape=(c.cam_px, c.cam_px, 1), dtype=np.uint8),
                    "proprio": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
                }
            )
        else:
            n = len(c.lookahead)
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2 * n + 2,), dtype=np.float32)
        # Camera sample grid in the blade frame (x right, y forward), mm.
        k = (np.arange(c.cam_px) - (c.cam_px - 1) / 2) * c.cam_mm_per_px
        gx, gy = np.meshgrid(k, -k)  # image row 0 is the far (forward) edge
        self._cam_grid = np.stack([gx.ravel(), gy.ravel()], axis=1)

    # -- geometry ---------------------------------------------------------

    def _point_at(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        s = s % self.perimeter
        i = int(np.searchsorted(self.s_at, s, side="right") - 1)
        i = min(i, len(self.line) - 1)
        t = (s - self.s_at[i]) / self.seg_len[i]
        d = self.seg[i] / self.seg_len[i]
        return self.line[i] + t * self.seg[i], d

    def _points_at(self, ss: np.ndarray) -> np.ndarray:
        ss = np.mod(ss, self.perimeter)
        i = np.clip(np.searchsorted(self.s_at, ss, side="right") - 1, 0, len(self.line) - 1)
        t = (ss - self.s_at[i]) / self.seg_len[i]
        return self.line[i] + t[:, None] * self.seg[i]

    def _track(self, p: np.ndarray) -> tuple[float, float]:
        """Nearest point on the line near the last progress, as (s, signed error).

        Searching only a window around the progress so far keeps the
        tracker from jumping across the tile at a notch. Error is
        positive outside the tile (waste side), negative inside.
        """
        lo, hi = self.s_track - 1.5, self.s_track + 4.0
        ss = np.linspace(lo, hi, 220)
        pts = self._points_at(ss)
        d = np.linalg.norm(pts - p, axis=1)
        j = int(np.argmin(d))
        s = ss[j]
        q, tan = self._point_at(s)
        # outward normal of a CCW outline is the tangent turned clockwise
        nrm = np.array([tan[1], -tan[0]])
        err = float(np.dot(p - q, nrm))
        if abs(err) < 0.6 * d[j]:  # near a corner the sign from one normal is unreliable
            err = d[j] * (1.0 if not self._inside(p) else -1.0)
        return float(s), err

    def _inside(self, p: np.ndarray) -> bool:
        x, y = self.line[:, 0], self.line[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cond = (y > p[1]) != (y2 > p[1])
        xi = x + (p[1] - y) * (x2 - x) / np.where(y2 - y == 0, 1e-12, y2 - y)
        return bool(np.sum(cond & (p[0] < xi)) % 2)

    # -- gym API ----------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c = self.cfg
        opts = options or {}
        # Start on a corner, as if a lead-in cut from the blank's edge
        # through the waste already reached the line there.
        start_corner = opts.get("start_corner", 0)
        self.s0 = self.s_at[start_corner * 24 + 23] + 0.05
        p, tan = self._point_at(self.s0)
        self.p = p.copy()
        self.phi = float(np.arctan2(tan[1], tan[0]))
        self.psi = self.phi
        self.s_track = self.s0
        self.progress = 0.0
        self.t = 0.0
        self.v = 0.0
        self.omega = 0.0
        self.load = 0.0
        self.broken = False
        self.freed = False
        self.kerf_pts = [self.p.copy()]
        self.kerf_r = [c.kerf / 2]
        if not hasattr(self, "_ws_line"):
            self._init_workspace()
        self._ws_kerf[:] = False
        self.covered = np.zeros(len(self.samples), dtype=bool)
        self._stamp(self.p, c.kerf / 2)
        self.log = []
        self.err = 0.0
        return self._obs(), self._info()

    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v = (a[0] + 1.0) / 2.0 * c.v_max
        omega = a[1] * np.radians(c.omega_max_deg)
        dt = c.dt

        # Two headings, both in the workpiece's frame:
        #   psi: where the blade's teeth point. Rube sets it directly by
        #        rotating the workpiece about the blade.
        #   phi: the direction the kerf is actually going. The blade's
        #        back rides in the kerf, so phi can only follow psi at
        #        the rate the blade can cut a curve (v / r_min), or at
        #        the pivot rate when the feed is nearly stopped.
        # The difference is twist in the blade: it loads the blade, and
        # too much of it snaps the blade.
        pivoting = v < c.v_pivot and abs(omega) > 1e-3
        self.psi += omega * dt
        twist = _wrap(self.psi - self.phi)
        cap = np.radians(c.pivot_rate_deg) if v < c.v_pivot else v / c.r_min
        turn = np.clip(c.follow_gain * twist, -cap, cap)
        # grain and blade wander, more of it the faster the feed
        wander = np.radians(c.wander_std_deg) * np.sqrt(dt) * (0.3 + v / c.v_max)
        self.phi += turn * dt + self.np_random.normal() * wander
        twist = _wrap(self.psi - self.phi)
        self.load = abs(np.degrees(twist)) / c.twist_break_deg * c.load_break
        # The blade cuts slightly off where it points (lead/drift).
        travel = self.phi + np.radians(c.lead_angle_deg)
        self.p = self.p + v * dt * np.array([np.cos(travel), np.sin(travel)])

        r_kerf = c.blade_width / 2 if pivoting else c.kerf / 2
        # the kerf between the last point and this one
        prev = self.kerf_pts[-1]
        n = max(1, int(np.ceil(np.linalg.norm(self.p - prev) / 0.05)))
        for k in range(1, n + 1):
            self._stamp(prev + (self.p - prev) * k / n, r_kerf)
        self.kerf_pts.append(self.p.copy())
        self.kerf_r.append(r_kerf)

        # Line samples the kerf centre passed within `cover_tol` of.
        seg_d = _dist_to_segments(self.samples, prev[None], self.p[None]) if np.any(self.p != prev) else np.linalg.norm(self.samples - self.p, axis=1)
        new = (~self.covered) & (seg_d < c.cover_tol)
        self.covered |= new
        newly = new.sum() * self.sample_len

        s_new, err = self._track(self.p)
        ds = s_new - self.s_track
        self.s_track = s_new
        self.progress += ds
        self.err = err
        self.v, self.omega = v, omega
        self.t += dt

        # Pivot hole: how far it reaches past the kerf into either side.
        bite = max(0.0, abs(err) + r_kerf - c.kerf / 2) if pivoting else abs(err)
        reward = (
            c.w_progress * newly
            - c.w_error * (bite / 0.25) ** 2 * dt
            - (c.w_pivot * dt if pivoting else 0.0)
            - c.w_load * self.load * dt
        )

        terminated = False
        if self.load > c.load_break:
            self.broken = True
            terminated = True
            reward -= c.break_penalty
        elif abs(err) > c.off_line_limit:
            terminated = True
            reward -= c.break_penalty
        elif self._closed(r_kerf):
            # The kerf has come back round into where it started: the
            # tile is free. The bonus is scaled by how much of the line
            # was really followed on the way.
            self.freed = True
            terminated = True
            reward += c.finish_bonus * float(self.covered.mean())
        truncated = self.t >= c.max_time

        self.log.append(
            dict(
                t=round(self.t, 3), x=round(float(self.p[0]), 4), y=round(float(self.p[1]), 4),
                phi=round(float(self.phi), 4), psi=round(float(self.psi), 4), v=round(float(v), 3), w=round(float(omega), 3),
                err=round(float(err), 4), pivot=bool(pivoting), load=round(float(self.load), 3),
                r=round(float(r_kerf), 3),
            )
        )
        return self._obs(), float(reward), terminated, truncated, self._info()

    def _closed(self, r_kerf: float) -> bool:
        """Has the kerf met its own start, after going round the tile?"""
        if self.progress < 0.5 * self.perimeter:
            return False
        start = np.array(self.kerf_pts[:6])
        gap = np.linalg.norm(start - self.p, axis=1).min()
        return bool(gap < r_kerf + self.cfg.kerf / 2 - 0.05)

    def _info(self):
        return dict(
            progress=self.progress, perimeter=self.perimeter, covered=float(self.covered.mean()), err=self.err,
            broken=self.broken, freed=self.freed, t=self.t, load=self.load,
        )

    # -- observation ------------------------------------------------------

    def _to_work(self, pts_blade: np.ndarray) -> np.ndarray:
        """Blade frame (x right, y forward) to workpiece frame."""
        f = np.array([np.cos(self.psi), np.sin(self.psi)])
        r = np.array([f[1], -f[0]])  # right of forward
        return self.p + pts_blade[:, :1] * r + pts_blade[:, 1:] * f

    def _to_blade(self, pts_work: np.ndarray) -> np.ndarray:
        f = np.array([np.cos(self.psi), np.sin(self.psi)])
        r = np.array([f[1], -f[0]])
        d = pts_work - self.p
        return np.stack([d @ r, d @ f], axis=1)

    def _obs(self):
        c = self.cfg
        proprio = np.array([self.v / c.v_max * 2 - 1, self.omega / np.radians(c.omega_max_deg)], dtype=np.float32)
        if c.obs_mode != "camera":
            pts = []
            for L in c.lookahead:
                q, _ = self._point_at(self.s_track + L)
                pts.append(self._to_blade(q[None])[0])
            return np.concatenate([np.ravel(pts), proprio]).astype(np.float32)
        return {"camera": self.camera(), "proprio": proprio}

    def camera(self) -> np.ndarray:
        """Greyscale top-down view around the blade: paper 230, line 90, kerf 10."""
        c = self.cfg
        w = self._to_work(self._cam_grid)
        ij = np.round((w - self._ws_origin) / self._ws_res).astype(int)
        h, wd = self._ws_line.shape
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < wd) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        img = np.full(len(w), 230, dtype=np.uint8)
        jj, ii = ij[ok, 1], ij[ok, 0]
        vals = np.where(self._ws_kerf[jj, ii], 10, np.where(self._ws_line[jj, ii], 90, 230))
        img[ok] = vals
        return img.reshape(c.cam_px, c.cam_px, 1)

    # The paper and the kerf as bitmaps in the workpiece frame, so the
    # camera is only a resample.
    def _init_workspace(self):
        c = self.cfg
        res = 0.05
        lo = self.line.min(axis=0) - 8.0
        hi = self.line.max(axis=0) + 8.0
        nx, ny = np.ceil((hi - lo) / res).astype(int) + 1
        self._ws_origin, self._ws_res = lo, res
        xs = lo[0] + np.arange(nx) * res
        ys = lo[1] + np.arange(ny) * res
        line = np.zeros((ny, nx), dtype=bool)
        a = self.line
        b = np.roll(a, -1, axis=0)
        # draw the line segment by segment, each in its own little box
        for p, q in zip(a, b):
            x0, y0 = np.minimum(p, q) - c.line_width
            x1, y1 = np.maximum(p, q) + c.line_width
            i0, i1 = np.searchsorted(xs, [x0, x1])
            j0, j1 = np.searchsorted(ys, [y0, y1])
            gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1])
            pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
            d = _dist_to_segments(pts, p[None], q[None])
            line[j0:j1, i0:i1] |= (d < c.line_width / 2).reshape(gx.shape)
        self._ws_line = line
        self._ws_kerf = np.zeros_like(line)
        self._ws_xs, self._ws_ys = xs, ys

    def _stamp(self, p: np.ndarray, r: float):
        xs, ys = self._ws_xs, self._ws_ys
        i0, i1 = np.searchsorted(xs, [p[0] - r, p[0] + r])
        j0, j1 = np.searchsorted(ys, [p[1] - r, p[1] + r])
        if i1 <= i0 or j1 <= j0:
            return
        gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1])
        self._ws_kerf[j0:j1, i0:i1] |= (gx - p[0]) ** 2 + (gy - p[1]) ** 2 < r * r


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _dist_to_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - proj, axis=2).min(axis=1)
