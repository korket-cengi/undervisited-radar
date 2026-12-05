// Runs main.ts on every public case in the kit and scores it with the
// kit's reference checker. Usage:
//   node tests/check.mjs <kit-dir>
// Also verifies determinism (two runs byte-identical) and output validity
// (only eligible ids, at most 10, no duplicates).

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const kit = process.argv[2];
if (!kit || !existsSync(join(kit, "examples/input"))) {
  console.error("usage: node tests/check.mjs <kit-dir>");
  process.exit(2);
}

const root = new URL("..", import.meta.url).pathname;
const tmp = join(root, "tests", ".tmp");
mkdirSync(tmp, { recursive: true });

const cases = ["ex1", ...Array.from({ length: 12 }, (_, i) => `p${String(i + 1).padStart(2, "0")}`)];
let passed = 0;
let points = 0;
for (const id of cases) {
  const input = join(kit, "examples/input", id + ".in");
  const ref = join(kit, "examples/reference", id + ".out");
  const out1 = join(tmp, id + ".out");
  const out2 = join(tmp, id + ".out2");
  execFileSync("node", [join(root, "main.ts"), input, out1], { stdio: "pipe" });
  execFileSync("node", [join(root, "main.ts"), input, out2], { stdio: "pipe" });
  const a = readFileSync(out1, "utf8");
  const b = readFileSync(out2, "utf8");
  const det = a === b;
  const ans = JSON.parse(a);
  const snap = JSON.parse(readFileSync(input, "utf8"));
  const elig = new Set(snap.games.filter((g) => g.visits < 25000).map((g) => g.id));
  const valid =
    Array.isArray(ans.ranked) &&
    ans.ranked.length <= 10 &&
    ans.ranked.every((x) => elig.has(x)) &&
    new Set(ans.ranked).size === ans.ranked.length;
  let checker = "";
  try {
    checker = execFileSync(
      "node",
      [join(kit, "examples/reference/checker/pack/main.ts"), input, ref, out1],
      { encoding: "utf8", stdio: ["pipe", "pipe", "pipe"] },
    ).trim();
  } catch (e) {
    checker = (e.stdout || "") + (e.stderr || "") + " exit=" + e.status;
  }
  const refObj = JSON.parse(readFileSync(ref, "utf8"));
  const bar = refObj.pass_at ?? (id === "ex1" ? 1.0 : 0.4);
  const m = checker.match(/score ([0-9.]+)/);
  const score = m ? parseFloat(m[1]) : NaN;
  const ok = /: pass/.test(checker);
  if (ok) {
    passed++;
    points += id === "ex1" ? 4 : 8;
  }
  console.log(`${id}: score=${score.toFixed(2)} bar=${bar} ${ok ? "PASS" : "FAIL"} det=${det} valid=${valid} picks=${ans.ranked.length} :: ${checker}`);
}
console.log(`\n${passed}/13 cases pass, dev points ${points}/100 (ex1=4, each practice=8)`);
