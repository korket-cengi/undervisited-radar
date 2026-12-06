// Undervisited Radar — rank the next Roblox breakout.
// Reads a snapshot of Roblox game records, writes a ranked shortlist of
// game ids most likely to pass 100,000 visits within 30 days.
// Model: logistic regression (weights.json) + isotonic calibration +
// soft week-type posterior on the platform drift; list length chosen by
// expected score over k = 0..10. Deterministic, stdlib only, no network.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Weights = {
  features: string[];
  weights: number[];
  mu: number[];
  sd: number[];
  isotonic: [number, number][];
  week_posterior: Record<string, [number, number]>;
  type_ranges: Record<string, [number, number]>;
};

const HERE = fileURLToPath(new URL(".", import.meta.url));
const MODEL: Weights = JSON.parse(readFileSync(join(HERE, "weights.json"), "utf8"));

// The weights file carries the policy tag this code was fitted for;
// refuse to run a mismatched pair instead of scoring silently wrong.
const POLICY_VERSION = "v2-expected-score";
if ((MODEL as unknown as { policy?: string }).policy !== undefined && (MODEL as unknown as { policy?: string }).policy !== POLICY_VERSION) {
  throw new Error(`weights policy mismatch: expected ${POLICY_VERSION}`);
}

const MAX_PICKS = 10;
// Rank weights of the checker: a pick at rank i earns 1/log2(i+1).
const RANK_W = Array.from({ length: MAX_PICKS }, (_, j) => 1 / Math.log2(j + 2));
const CUM_W = [0];
for (const w of RANK_W) CUM_W.push(CUM_W[CUM_W.length - 1] + w);

function logSlope(vals: number[]): number {
  const n = vals.length;
  if (n < 2) return 0;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    xs.push(i);
    ys.push(Math.log(vals[i] + 1));
  }
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function median(vals: number[]): number {
  const s = [...vals].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function mean(vals: number[]): number {
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function popStd(vals: number[]): number {
  const m = mean(vals);
  return Math.sqrt(vals.reduce((a, b) => a + (b - m) * (b - m), 0) / vals.length);
}

// Projected 30-day total under capped compounding growth: the daily rate
// (log-slope over the game's nonzero days, capped at 0.25/day) runs for 14
// more days, then the level holds flat. Used as a feature, not the ranking.
function cappedProj(g: Game): number {
  const nz = g.daily_visits.filter((v) => v > 0);
  let r = nz.length >= 2 ? logSlope(nz.slice(-14)) : 0;
  r = Math.max(-0.05, Math.min(r, 0.25));
  const last = g.daily_visits[g.daily_visits.length - 1];
  let tot = g.visits;
  for (let t = 1; t <= 30; t++) {
    const lvl = t <= 14 ? last * Math.exp(r * t) : last * Math.exp(r * 14);
    tot += lvl;
  }
  return tot;
}

function features(g: Game, medLogLast3: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nz = d.filter((v) => v > 0);
  const last3 = mean(d.slice(-3));
  const last7 = mean(d.slice(-7));
  const first7 = mean(d.slice(0, 7));
  const prev3 = n >= 6 ? mean(d.slice(-6, -3)) : last3;
  const med = median(d);
  const mx = Math.max(...d);
  const m = mean(d);
  const rEff = logSlope(nz.slice(-14));
  const r7 = logSlope(d.slice(-7));
  const r3 = logSlope(d.slice(-3));
  const fav = g.favorites / Math.max(g.visits, 1);
  const sess = g.avg_session_min;
  const age = g.days_since_release;
  const young = age <= 5 ? 1 : 0;
  const firstDay = nz.length > 0 ? nz[0] : 0;
  const launchMax = nz.length > 0 ? Math.max(...nz.slice(0, 3)) : 0;
  const proj = cappedProj(g);
  const up = d.slice(1).filter((v, i) => v > d[i]).length / Math.max(n - 1, 1);
  return [
    Math.log1p(last3) - medLogLast3, // log_last3_rel
    Math.log1p(g.visits), // log_visits
    rEff, // r_eff
    r7, // r7
    r3, // r3
    r7 - rEff, // accel
    fav, // fav
    sess, // sess
    Math.log(age), // log_age
    young, // young
    Math.log1p(firstDay), // log_first_day
    Math.log1p(launchMax) - medLogLast3, // launch_max_rel
    mx > 0 ? d[d.length - 1] / mx : 0, // last_over_max
    med > 0 ? Math.log(mx / med) : Math.log(10), // log_spike
    prev3 > 0 ? Math.log(last3 / prev3) : Math.log(10), // log_trend
    first7 > 0 ? Math.log(last7 / first7) : Math.log(10), // log_growth7
    up, // up
    m > 0 ? popStd(d) / m : 0, // cv
    Math.log1p(proj), // log_proj
    rEff * fav * 10, // r_x_fav
    rEff * sess / 10, // r_x_sess
    rEff * Math.log1p(last3), // r_x_last3
    young * Math.log1p(launchMax), // young_x_launch
    young * fav * 10, // young_x_fav
  ];
}

function scoreGame(x: number[]): number {
  let z = MODEL.weights[MODEL.weights.length - 1];
  for (let i = 0; i < x.length; i++) {
    z += MODEL.weights[i] * ((x[i] - MODEL.mu[i]) / MODEL.sd[i]);
  }
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

// Calibrated breakout probability: the raw logistic scores are badly
// overconfident (trained with a 15x positive weight), so map them through
// the isotonic (PAVA) table fitted on the 13 public cases.
function calibrate(p: number): number {
  let q = MODEL.isotonic[0][1];
  for (const [x, v] of MODEL.isotonic) {
    if (p >= x) q = v;
    else break;
  }
  return q;
}

// Soft week-type posterior: one Gaussian on the platform's day-13/day-0
// visit ratio per type. No hard gates — a week near a boundary blends.
function weekPosterior(plat: number): Record<string, number> {
  const raw: Record<string, number> = {};
  let tot = 0;
  for (const [t, [m, s]] of Object.entries(MODEL.week_posterior)) {
    const v = Math.exp(-0.5 * ((plat - m) / s) ** 2) / s;
    raw[t] = v;
    tot += v;
  }
  for (const t of Object.keys(raw)) raw[t] /= tot;
  return raw;
}

// Mean denominator of the checker score for a list of length k when the
// true breakout count is uniform in [lo, hi] (checker caps at 10 ranks).
function denMean(k: number, lo: number, hi: number): number {
  let s = 0;
  for (let m = lo; m <= hi; m++) s += CUM_W[Math.min(Math.max(k, m), MAX_PICKS)];
  return s / (hi - lo + 1);
}

function rankSnapshot(snap: { games: Game[] }): string[] {
  const eligible = snap.games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  const medLogLast3 = median(eligible.map((g) => Math.log1p(mean(g.daily_visits.slice(-3)))));
  const tot0 = snap.games.reduce((a, g) => a + g.daily_visits[0], 0);
  const tot13 = snap.games.reduce((a, g) => a + g.daily_visits[g.daily_visits.length - 1], 0);
  const plat = tot0 > 0 ? tot13 / tot0 : 1;
  const post = weekPosterior(plat);
  // Rank by raw probability (isotonic is monotone, so this is the same
  // order as ranking by calibrated q); keep the calibrated values for
  // the expected-score math below.
  const scored = eligible
    .map((g) => ({ id: g.id, p: scoreGame(features(g, medLogLast3)) }))
    .sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
  const qs = scored.map((s) => calibrate(s.p));
  const n = Math.min(MAX_PICKS, scored.length);
  const cumNum = [0];
  for (let i = 0; i < n; i++) cumNum.push(cumNum[i] + RANK_W[i] * qs[i]);
  // Expected score of each prefix length k = 0..n: a no-breakout week
  // scores 1 for the empty list and 0 otherwise; a breakout week scores
  // E[correct weight] / E[denominator] under the type posterior. Pick the
  // length with the highest expected score (ties keep the shorter list).
  let bestK = 0;
  let bestVal = post.none ?? 0;
  for (let k = 1; k <= n; k++) {
    let e = 0;
    for (const [t, pt] of Object.entries(post)) {
      if (t === "none") continue;
      const [lo, hi] = MODEL.type_ranges[t];
      e += pt * (cumNum[k] / denMean(k, lo, hi));
    }
    if (e > bestVal + 1e-4) {
      bestVal = e;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((s) => s.id);
}

function runCase(inPath: string, outPath: string): void {
  const snap = JSON.parse(readFileSync(inPath, "utf8")) as { games: Game[] };
  if (!Array.isArray(snap.games)) {
    throw new Error(`invalid snapshot ${inPath}: no games array`);
  }
  // Drop malformed records instead of crashing the whole case: a game
  // without a daily series cannot be scored and must not block the rest.
  snap.games = snap.games.filter(
    (g) => g && typeof g.id === "string" && Array.isArray(g.daily_visits),
  );
  // Drop records without a numeric visits total: eligibility (<25,000)
  // cannot be judged for them, and a NaN would poison the ranking.
  snap.games = snap.games.filter((g) => typeof g.visits === "number" && Number.isFinite(g.visits));
  const ranked = rankSnapshot(snap);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

function main(): void {
  const [inArg, outArg] = process.argv.slice(2);
  if (inArg && outArg) {
    runCase(inArg, outArg);
    return;
  }
  // The grader mounts the case at /input and reads /output; under the
  // process driver (local grade-local) the same mounts arrive as env vars
  // MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR instead of real paths.
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  if (!existsSync(inDir)) {
    throw new Error(`no input directory ${inDir} and no input/output arguments given`);
  }
  mkdirSync(outDir, { recursive: true });
  const files = readdirSync(inDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const f of files) {
    const id = basename(f, ".in");
    runCase(join(inDir, f), join(outDir, id + ".out"));
  }
}

main();
