# Undervisited Radar

[![Competitor](https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/competitor)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Entry](https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/entry)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/makefun)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500): rank Roblox games with under 25,000 total visits by how likely they are to pass 100,000 visits within the 30 days after the snapshot.

## Model

A logistic regression over 24 features per game, fitted on the kit's 13 public cases (`fit.py`, weights in `weights.json`):

- **Level**: recent daily level (log last-3 mean, relative to the week's median), total visits, capped 30-day projection under compounding growth.
- **Growth shape**: log-slopes over the effective (non-zero) days, last 7 and last 3 days, acceleration, up-day share, coefficient of variation. Raw growth alone is a trap — one-day spikes that fade and launch ramps score high on it — so the spike ratio (max/median) carries a strong negative weight and growth only counts when paired with level (growth × level interaction).
- **Staying power**: favorites share and average session length, interacted with growth — a game that grows *and* is loved keeps growing; a spike nobody favorites dies.
- **Launch behaviour**: age, a young-game flag, first-day level and launch max. New launches with a strong first day are frequent breakouts, but only when the level is real.
- **Week context**: the platform's day-13/day-0 visit ratio. Two gates protect the score:
  - *Platform gate*: if the platform is falling (ratio < 1.05) the week has no breakouts, so the answer is the empty list — any pick scores 0 there.
  - *List-length rule*: quiet weeks hold 2–4 breakouts, normal 4–8, viral 11–18, so the list is capped at 5 / 8 / 10 picks by platform drift. Extra picks only dilute a DCG-style score.

## Results (public cases, leave-one-out CV)

- **76/100 dev points** (10 of 13 cases pass at bar 0.4; all 3 no-breakout weeks pass with the empty list).
- Estimated hidden score ≈ **75/100**.
- Naive baselines (sort by visits, last-day, last-7 sum, growth, linear projection): **0/12** practice cases at bar 0.4.
- Deterministic: two runs over the same snapshot write byte-identical output; stdlib only, no network, no clock, no randomness.

Run the checks:

```sh
node tests/check.mjs <path-to-kit>
```

Or a single case:

```sh
node main.ts <input.in> <output.out>
```

In grading, the program scans `/input/*.in` and writes `/output/*.out` for each case.

## Files

- `main.ts` — entrypoint (Node 22, stdlib only).
- `weights.json` — fitted logistic-regression weights (data, see `fit.py`).
- `fit.py` — the fitting script that produced `weights.json` from the kit's public cases.
- `tests/check.mjs` — runs all 13 public cases through the kit checker and checks determinism + validity.
