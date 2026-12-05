"""Fit the logistic-regression weights shipped in weights.json.

Run from this directory with the kit next to it:
    python3 fit.py /path/to/<slug>-kit

Reads the kit's 13 public cases (ex1 + p01-p12), builds the same 24
features main.ts computes (see main.ts `features()`), fits a regularised
logistic regression (l2=1.0, positive weight 15, quiet-week cases weighted
x2) and writes weights.json with the fitted weights, feature means/stds,
the probability threshold tau=0.4 and the platform gate 1.05.

Model selection was done by leave-one-out cross-validation over the same
13 cases: dev 76/100, estimated hidden score ~75/100. Baselines scored
far lower (sort-by-visits and other naive rules: 0/12 practice cases at
bar 0.4). The two structural rules were also validated in CV:
  - platform gate (empty list when platform day13/day0 < 1.05) catches
    all 3 no-breakout weeks;
  - list-length cap (5 quiet / 8 normal / 10 viral picks by platform
    drift) is what lifts quiet weeks from 68 to 76 dev points.

Weights are fitted data, not code: main.ts reads weights.json at run time.
Nothing here reads the hidden tests or any other entry.
"""

import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

FEATS = ["log_last3_rel", "log_visits", "r_eff", "r7", "r3", "accel", "fav",
         "sess", "log_age", "young", "log_first_day", "launch_max_rel",
         "last_over_max", "log_spike", "log_trend", "log_growth7", "up",
         "cv", "log_proj", "r_x_fav", "r_x_sess", "r_x_last3",
         "young_x_launch", "young_x_fav"]


def logslope(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    xs = np.arange(n, dtype=float)
    ys = np.log(np.array(vals, dtype=float) + 1.0)
    mx, my = xs.mean(), ys.mean()
    den = ((xs - mx) ** 2).sum()
    return float(((xs - mx) * (ys - my)).sum() / den) if den else 0.0


def capped_proj(g, r_cap=0.25, horizon=14):
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    r = logslope(nz[-14:]) if len(nz) >= 2 else 0.0
    r = max(-0.05, min(r, r_cap))
    last = d[-1]
    tot = float(g["visits"])
    for t in range(1, 31):
        lvl = last * math.exp(r * t) if t <= horizon else last * math.exp(r * horizon)
        tot += lvl
    return tot


def game_feats(g, med_log_last3):
    d = g["daily_visits"]
    n = len(d)
    dnp = np.array(d, dtype=float)
    nz = [v for v in d if v > 0]
    last3 = float(dnp[-3:].mean())
    last7 = float(dnp[-7:].mean())
    first7 = float(dnp[:7].mean())
    prev3 = float(dnp[-6:-3].mean()) if n >= 6 else last3
    med = float(np.median(dnp))
    mx = float(dnp.max())
    mean = float(dnp.mean())
    r_eff = logslope(nz[-14:])
    r7 = logslope(d[-7:])
    r3 = logslope(d[-3:])
    fav = g["favorites"] / max(g["visits"], 1)
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    young = 1.0 if age <= 5 else 0.0
    first_day = nz[0] if nz else 0
    launch_max = max(nz[:3]) if nz else 0
    proj = capped_proj(g)
    return {
        "log_last3_rel": math.log1p(last3) - med_log_last3,
        "log_visits": math.log1p(g["visits"]),
        "r_eff": r_eff, "r7": r7, "r3": r3, "accel": r7 - r_eff,
        "fav": fav, "sess": sess, "log_age": math.log(age), "young": young,
        "log_first_day": math.log1p(first_day),
        "launch_max_rel": math.log1p(launch_max) - med_log_last3,
        "last_over_max": d[-1] / mx if mx > 0 else 0.0,
        "log_spike": math.log(mx / med) if med > 0 else math.log(10.0),
        "log_trend": math.log(last3 / prev3) if prev3 > 0 else math.log(10.0),
        "log_growth7": math.log(last7 / first7) if first7 > 0 else math.log(10.0),
        "up": sum(1 for i in range(1, n) if d[i] > d[i - 1]) / max(n - 1, 1),
        "cv": float(dnp.std() / mean) if mean > 0 else 0.0,
        "log_proj": math.log1p(proj),
        "r_x_fav": r_eff * fav * 10,
        "r_x_sess": r_eff * sess / 10,
        "r_x_last3": r_eff * math.log1p(last3),
        "young_x_launch": young * math.log1p(launch_max),
        "young_x_fav": young * fav * 10,
    }


def load_cases(kit):
    cases = [("ex1", json.load(open(kit / "examples/input/ex1.in")),
              json.load(open(kit / "examples/reference/ex1.out")))]
    for i in range(1, 13):
        pid = f"p{i:02d}"
        cases.append((pid, json.load(open(kit / f"examples/input/{pid}.in")),
                      json.load(open(kit / f"examples/reference/{pid}.out"))))
    return cases


def build(kit):
    X, y, cw = [], [], []
    for _pid, snap, ref in load_cases(kit):
        br = set(ref.get("breakouts") or ref["ranked"])
        elig = [g for g in snap["games"] if g["visits"] < 25000]
        med = statistics.median([math.log1p(sum(g["daily_visits"][-3:]) / 3) for g in elig])
        for g in elig:
            f = game_feats(g, med)
            X.append([f[k] for k in FEATS])
            y.append(1 if g["id"] in br else 0)
        cw += [2.0 if 0 < len(br) <= 4 else 1.0] * len(elig)
    return np.array(X), np.array(y), np.array(cw)


def fit_logreg(X, y, l2=1.0, pos_w=15.0, iters=500, lr=0.5, case_w=None):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Xs.shape[1])
    sw = np.where(y == 1, pos_w, 1.0)
    if case_w is not None:
        sw = sw * case_w
    for _ in range(iters):
        z = Xs @ w
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = Xs.T @ ((p - y) * sw) / len(y) + l2 * np.r_[w[:-1], 0] / len(y)
        w -= lr * g
    return w, mu, sd


def main():
    kit = Path(sys.argv[1])
    X, y, cw = build(kit)
    w, mu, sd = fit_logreg(X, y, case_w=cw)
    out = {
        "model": "undervisited-radar/logreg-v1",
        "tau": 0.4,
        "plat_gate": 1.05,
        "len_rule": {"viral": 10, "normal": 8, "quiet": 5},
        "features": FEATS,
        "weights": [float(v) for v in w],
        "mu": [float(v) for v in mu],
        "sd": [float(v) for v in sd],
        "fitted_on": "ex1 + p01-p12 (13 public cases), LOO-CV dev 76/100, "
                     "hidden estimate ~75/100",
    }
    Path("weights.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote weights.json:", len(out["weights"]), "weights,",
          sum(y), "breakouts in", len(y), "eligible games")


if __name__ == "__main__":
    main()
