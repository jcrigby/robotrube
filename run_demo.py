"""Run the scroll saw sim with a few policies, print scores, and export
replays (JSON) and a picture (PNG) of each cut.

    python run_demo.py [outdir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from rube.baseline import PursuitPolicy, RandomPolicy
from rube.scroll_saw_env import SawConfig, ScrollSawEnv

SCENARIOS = {
    "baseline": dict(label="Pursuit + pivot at corners", policy=dict()),
    "rushed": dict(label="Same, but feeding fast", policy=dict(feed=1.0, slow_feed=0.75)),
    "no_pivot": dict(label="Pursuit only, never stops to pivot", policy=dict(pivot_deg=181.0)),
    "naive": dict(label="Pursuit + pivot, ignoring blade limits", policy=dict(r_min=0.3, pivot_rate_deg=120.0), replay_seed=6),
    "random": dict(label="Random actions", policy=None),
}


def run(name: str, seed: int, cfg: SawConfig):
    env = ScrollSawEnv(cfg)
    obs, info = env.reset(seed=seed)
    spec = SCENARIOS[name]
    pol = RandomPolicy(np.random.default_rng(seed)) if spec["policy"] is None else PursuitPolicy(cfg, **spec["policy"])
    total = 0.0
    cams = {}
    while True:
        obs, r, term, trunc, info = env.step(pol(obs))
        total += r
        if len(env.log) % 10 == 0:
            cams[len(env.log) - 1] = obs["camera"][..., 0]
        if term or trunc:
            break
    return env, total, info, cams


def score(env: ScrollSawEnv, total: float, info: dict) -> dict:
    c = env.cfg
    e = np.array([l["err"] for l in env.log])
    r = np.array([l["r"] for l in env.log])
    into_piece = np.maximum(0, r - e - c.kerf / 2)     # past the nominal half kerf, into the tile
    into_waste = np.maximum(0, r + e - c.kerf / 2)     # into the neighbour (or waste)
    done = info["covered"] >= 0.99 and info["progress"] >= env.perimeter - 1.0
    return dict(
        finished=bool(done),
        broken=bool(info["broken"]),
        fraction_cut=round(min(1.0, info["progress"] / env.perimeter), 3),
        line_followed=round(info["covered"], 3),
        worst_missed_line_mm=round(float(missed_line(env)), 3),
        time_s=round(info["t"], 1),
        mean_abs_err_mm=round(float(np.abs(e).mean()), 3),
        p95_abs_err_mm=round(float(np.percentile(np.abs(e), 95)), 3),
        max_abs_err_mm=round(float(np.abs(e).max()), 3),
        within_quarter_mm=round(float((np.abs(e) <= 0.25).mean()), 3),
        max_bite_into_piece_mm=round(float(into_piece.max()), 3),
        max_bite_into_neighbour_mm=round(float(into_waste.max()), 3),
        pivot_s=round(sum(l["pivot"] for l in env.log) * c.dt, 1),
        max_blade_load=round(float(max(l["load"] for l in env.log)), 2),
        reward=round(total, 1),
    )


def missed_line(env: ScrollSawEnv) -> float:
    """Farthest any part of the printed line is from the kerf centre path."""
    k = np.array([[l["x"], l["y"]] for l in env.log])
    best = np.full(len(env.samples), np.inf)
    for i in range(0, len(k), 200):
        chunk = k[i:i + 200]
        best = np.minimum(best, np.linalg.norm(env.samples[:, None] - chunk[None], axis=2).min(axis=1))
    return best.max()


def draw(env: ScrollSawEnv, title: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(7, 5.6), dpi=150)
    line = np.vstack([env.line, env.line[:1]])
    ax.plot(line[:, 0], line[:, 1], color="#888", lw=0.8, label="printed line")
    k = np.array([[l["x"], l["y"]] for l in env.log])
    e = np.abs([l["err"] for l in env.log])
    seg = np.stack([k[:-1], k[1:]], axis=1)
    lc = LineCollection(seg, cmap="plasma", norm=plt.Normalize(0, 0.6), lw=1.6)
    lc.set_array(e[1:])
    ax.add_collection(lc)
    piv = np.array([[l["x"], l["y"]] for l in env.log if l["pivot"]])
    if len(piv):
        ax.scatter(piv[:, 0], piv[:, 1], s=40, facecolors="none", edgecolors="#0a7", lw=0.8, label="pivots")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("mm")
    fig.colorbar(lc, ax=ax, label="|distance from line| (mm)", shrink=0.8)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    cfg = SawConfig()
    summary = {}
    replays = {}
    for name, spec in SCENARIOS.items():
        scores = []
        for seed in range(10):
            env, total, info, cams = run(name, seed, cfg)
            scores.append(score(env, total, info))
            if seed == spec.get("replay_seed", 0):
                draw(env, f"{spec['label']} (seed {seed})", out / f"cut_{name}.png")
                replays[name] = dict(
                    label=spec["label"],
                    seed=seed,
                    score=scores[-1],
                    log=env.log,
                )
        agg = {
            "finished": f"{sum(s['finished'] for s in scores)}/10",
            "broken": f"{sum(s['broken'] for s in scores)}/10",
        }
        for key in ["fraction_cut", "line_followed", "worst_missed_line_mm", "time_s", "mean_abs_err_mm", "p95_abs_err_mm", "max_abs_err_mm",
                    "within_quarter_mm", "max_bite_into_piece_mm", "pivot_s", "reward"]:
            agg[key] = round(float(np.mean([s[key] for s in scores])), 3)
        summary[name] = dict(label=spec["label"], mean_over_10_seeds=agg)
        print(name, json.dumps(agg))
    env = ScrollSawEnv(cfg)
    meta = dict(
        line=np.round(env.line, 4).tolist(),
        config={k: v for k, v in vars(cfg).items() if not isinstance(v, tuple)},
        perimeter=env.perimeter,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "replays.json").write_text(json.dumps(dict(meta=meta, runs=replays, summary=summary)))


if __name__ == "__main__":
    main()
