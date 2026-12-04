# robotrube

Rube the Robot is the one robot employee of Geno Labs. Rube is trained
with reinforcement learning to do woodworking the way a person does it,
with ordinary shop tools rather than CNC or laser.

Rube's first job: feed a blank through a scroll saw and cut out a curved
spectre tile for the Missing Piece Puzzle Box. Rube is told only one
thing: trace the design on the paper glued to the wood.

This repo starts with a simulation of that job.

![Baseline cut](docs/cut_baseline.png)

## The simulation

`rube/scroll_saw_env.py` is a Gymnasium environment, 2-D, top down.

- **The saw.** The blade is fixed. Rube can only push the blank into it
  (feed) and turn the blank about it. The blade cuts only where its teeth
  face, so the kerf can't move sideways. While feeding it follows the
  teeth no tighter than `r_min` (2.5 mm); with the feed stopped it can be
  pivoted at up to 90°/s, which sweeps a hole the blade's width (1.4 mm).
  Turning the blank faster than the kerf can follow twists the blade, and
  20° of twist snaps it. The blade drifts 2° off where it points, and
  grain adds wander that grows with feed.
- **What Rube sees.** A 48 × 48 greyscale camera centred on the blade,
  0.25 mm a pixel: paper, the printed line, black kerf. Plus its last
  feed and turn. `obs_mode="state"` gives look-ahead points on the line
  instead, for fast RL experiments.
- **Actions.** Feed 0 to 6 mm/s and turn rate ±120°/s, every 1/20 s.
- **Reward.** Length of line newly followed (kerf centre within 0.3 mm,
  so cutting across a corner earns nothing for what it skips), minus
  squared error, minus a little for pivot time and blade twist. A snapped
  blade or wandering 3 mm off ends the run; cutting all the way round
  until the kerf meets its own start frees the tile and ends it with a
  bonus.

All the numbers are in `SawConfig`. They are reasonable guesses for a #5
blade in 12 mm hardwood, not measurements yet.

The tile is ported from
[offkilter](https://github.com/jcrigby/offkilter)'s
`crates/ok-sketch/src/spectre.rs` (`SPECTRE` and `curved_tile` with
`Curve::Arc`): 9 mm edge and arc bulge 0.3, as in its `spectre-box`
example, and matches the Rust output point for point. It is the sharp
tile: the box top's router-bit fillets and 0.7 mm gap are not applied.

## Baseline

`rube/baseline.py` is a hand-written policy that only looks at the
camera: pure pursuit on the line pixels 0.8 mm ahead, and a pivot when the
line bends more than 25°. It knows two facts about the blade (its tightest
curve and pivot rate), as a person learns them at the saw.

Means over 10 seeds (`python run_demo.py out`):

| Policy | Tile freed | Blade snapped | Line followed | Mean error (mm) | Worst gap to line (mm) | Corner bite into piece (mm) | Time (s) |
|---|---|---|---|---|---|---|---|
| Pursuit + pivot at corners | 10/10 | 0/10 | 99.7% | 0.10 | 0.4 | 0.67 | 46 |
| Same, but feeding fast | 10/10 | 0/10 | 99.7% | 0.10 | 0.4 | 0.70 | 34 |
| Pursuit only, never stops to pivot | 0/10 | 0/10 | 11.8% | 0.88 | 26.8 | 1.17 | 12 |
| Pursuit + pivot, ignoring blade limits | 8/10 | 2/10 | 88.3% | 0.10 | 5.1 | 0.66 | 38 |
| Random actions | 0/10 | 0/10 | 1.8% | 1.08 | 36.9 | 0.32 | 2 |

The baseline follows the line well, but every pivot leaves a round hole
that bites up to 0.7 mm into the piece at the corners. Beating that is
the first job for RL, for instance by learning to loop around outside
corners in the waste the way experienced scroll sawyers do.

## Run it

```sh
pip install -r requirements.txt
python run_demo.py out                    # scores, PNGs, replays
python -m pytest tests                    # tile geometry, and that a finished run really frees the tile
python export_web.py out web/replays.json # data for the replay page
cd web && python -m http.server           # open http://localhost:8000
```

```python
from rube.scroll_saw_env import ScrollSawEnv
env = ScrollSawEnv()
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([0.4, 0.0])
```

## Next

1. Train PPO on the camera env and compare with the baseline.
2. Cut a whole board: the box top's 25 tiles in one sheet, where each kerf
   is the gap between two pieces and the order of cuts matters.
3. Calibrate against the real saw (a 20-year-old DeWalt): blade width,
   kerf, drift and feed limits measured on scrap.
4. Decide how Rube holds and turns the blank, which sets the real action
   limits.
