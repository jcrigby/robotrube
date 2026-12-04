"""Pack out/replays.json into a compact web/replays.json for the replay page."""
import json, sys
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "out") / "replays.json"
dst = Path(sys.argv[2] if len(sys.argv) > 2 else "web/replays.json")
d = json.loads(src.read_text())
runs = {}
for name, r in d["runs"].items():
    L = r["log"]
    col = lambda k, n: [round(l[k], n) for l in L]
    runs[name] = dict(
        label=r["label"], seed=r["seed"], score=r["score"],
        x=col("x", 3), y=col("y", 3), psi=col("psi", 3), phi=col("phi", 3),
        v=col("v", 2), w=col("w", 2), err=col("err", 3), load=col("load", 2), r=col("r", 3),
        pivot=[1 if l["pivot"] else 0 for l in L],
    )
meta = d["meta"]
meta["line"] = [[round(a, 3), round(b, 3)] for a, b in meta["line"]]
out = dict(meta=meta, runs=runs, summary=d["summary"])
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, separators=(",", ":")))
print(dst, dst.stat().st_size)
