# Undervisited Radar

[![Competitor](https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/competitor)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Entry](https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/entry)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/api/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/badge/makefun)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500): rank Roblox games with under 25,000 total visits by how likely they are to pass 100,000 visits within the 30 days after the snapshot.

## Model

Logistic regression over 24 features per game (weights in `weights.json`), calibrated with isotonic regression, plus a soft week-type posterior on the platform's day-13/day-0 visit ratio. The list length (0–10) is chosen to maximize expected score; an empty list is sent when a no-breakout week is the best bet. Public cases: **84/100 dev points** (was 76). Deterministic: two runs write byte-identical output; stdlib only, no network.

Run a single case: `node main.ts <input.in> <output.out>`. In grading, the program scans `/input/*.in` and writes `/output/*.out` for each case.

## Files

- `main.ts` — entrypoint (Node 22, stdlib only).
- `weights.json` — fitted weights, isotonic calibration table, week-type posterior (data).
