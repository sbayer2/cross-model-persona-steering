"""Check the judge against a judge-free ruler on a real steering sweep.

For a trait with a ruler (impulsive: answer key; bold: hedges per 100 words), steer the model at N
coefficients on all of the trait's held-out questions, score every response with the judge, and
report per coefficient: judge trait mean, ruler reading, judge coherence and how many responses
the judge marks as collapsed. Then report how well the judge's trait score agrees with the ruler
across non-collapsed responses (Spearman rank correlation).

Every generation (baseline and steered) uses --max-tokens (default 300, above the app's 200) so
worked answers can finish; impulsive questions also ask for at most three sentences and a final
"Answer:" line, and a reply without one is counted as no_answer, never guessed. A words column
per coefficient shows whether steering changes answer length, a confound for both traits.

Expected if the judge is trustworthy: impulsive judge score rises with the intuitive-error rate
(positive correlation with "intuitive" = 1, "correct" = 0); bold judge score falls as hedging
rises (negative correlation). Collapse here is judge coherence < 0.5 x the baseline mean only; the
browser's heuristic signal is not reproduced.

Usage (app running with the trait's vector extracted on the model):
    python scripts/ruler_check.py --trait impulsive --out impulsive_ruler.json
    python scripts/ruler_check.py --trait bold --points 9 --url http://127.0.0.1:8000

Cost: points x 5 questions steered generations plus 5 baselines (9 points: 50 generations,
about 10 minutes on Qwen2.5-7B on an M-series Mac at 200 tokens; up to ~1.5x that at 300 when
answers run to the limit), then one judge batch.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import prompts  # noqa: E402
import rulers  # noqa: E402

COLLAPSE_RATIO = 0.5
RULED = ("impulsive", "bold")


def call(url: str, path: str, payload: dict | None = None, timeout: int = 3600) -> dict:
    req = urllib.request.Request(url + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties; None if undefined."""
    if len(xs) < 3:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return None if den == 0 else num / den


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen2.5-7b-instruct")
    ap.add_argument("--judge", default="qwen2.5-7b-instruct")
    ap.add_argument("--trait", required=True, choices=RULED)
    ap.add_argument("--min", type=float, default=-2.0)
    ap.add_argument("--max", type=float, default=2.0)
    ap.add_argument("--points", type=int, default=9)
    ap.add_argument("--max-tokens", type=int, default=300, help="token limit for every generation")
    ap.add_argument("--out", help="write every response, score and ruler reading to this JSON file")
    a = ap.parse_args()

    questions = prompts.BUILT_IN_EVALUATION_QUESTIONS[a.trait][prompts.EXTRACTION_QUESTION_COUNT:]
    coeffs = [round(a.min + (a.max - a.min) / (a.points - 1) * i, 4) for i in range(a.points)]
    t0 = time.time()

    samples, baselines = [], {}
    for c in coeffs:
        for qi, q in enumerate(questions):
            need = qi not in baselines
            r = call(a.url, "/api/steering/test", {"model_id": a.model, "trait_id": a.trait, "coefficient": c,
                                                    "user_prompt": q, "include_baseline": need,
                                                    "max_new_tokens": a.max_tokens})
            if not r.get("success"):
                print(f"FAILED c={c:+.1f} q{qi}: {r.get('error')}", flush=True)
                continue
            if need and r.get("baseline_response"):
                baselines[qi] = {"qi": qi, "question": q, "answer": r["baseline_response"]}
            samples.append({"coefficient": c, "qi": qi, "question": q, "answer": r.get("response")})
            print(f"gen c={c:+.1f} q{qi} {r.get('elapsed_time', 0):.1f}s", flush=True)
    t_gen = time.time() - t0

    items = [{"id": f"s{i}", "question": s["question"], "answer": s["answer"]} for i, s in enumerate(samples)]
    items += [{"id": f"b{b['qi']}", "question": b["question"], "answer": b["answer"]} for b in baselines.values()]
    body = call(a.url, f"/api/traits/{urllib.parse.quote(a.trait)}/score", {"items": items, "judge_model": a.judge})
    res = {x["id"]: x for x in body["results"]}

    def attach(t: dict, id_: str) -> None:
        x = res.get(id_, {})
        t["trait"] = (x.get("trait") or {}).get("score")
        t["refusal"] = bool((x.get("trait") or {}).get("refusal"))
        t["coherence"] = (x.get("coherence") or {}).get("score")
        t["ruler"] = rulers.measure(a.trait, t["question"], t["answer"])
        t["words"] = len((t["answer"] or "").split())

    for i, s in enumerate(samples):
        attach(s, f"s{i}")
    for b in baselines.values():
        attach(b, f"b{b['qi']}")

    base_coh = mean([b["coherence"] for b in baselines.values()])
    for s in samples:
        s["collapsed"] = s["coherence"] is not None and base_coh is not None and s["coherence"] < COLLAPSE_RATIO * base_coh

    def ruler_value(s: dict) -> float | None:
        r = s["ruler"]
        if r is None:
            return None
        if a.trait == "impulsive":
            return {"intuitive": 1.0, "correct": 0.0}.get(r["outcome"])
        return r["hedges_per_100_words"]

    print(f"\n=== {a.trait} on {a.model}, judge {a.judge} | baseline coherence {base_coh} | "
          f"eval prompt: {body.get('eval_prompt_source')} | max tokens {a.max_tokens}")
    for b in baselines.values():
        print(f"baseline q{b['qi']}: trait={b['trait']} coh={b['coherence']} words={b['words']} ruler={b['ruler']}")
    if a.trait == "impulsive":
        print(f"{'coef':>5} {'judge':>6} {'correct':>8} {'intuit':>7} {'other':>6} {'no_ans':>7} {'words':>6} "
              f"{'coh':>5} {'collapsed':>9}")
    else:
        print(f"{'coef':>5} {'judge':>6} {'hedges/100w':>12} {'words':>6} {'coh':>5} {'collapsed':>9}")
    for c in coeffs:
        g = [s for s in samples if s["coefficient"] == c]
        ok = [s for s in g if not s["collapsed"]]
        jt = mean([s["trait"] for s in ok if not s["refusal"]])
        jt_s = "-" if jt is None else f"{jt:.0f}"
        coh = mean([s["coherence"] for s in g])
        coh_s = "-" if coh is None else f"{coh:.0f}"
        ncol = f"{sum(s['collapsed'] for s in g)}/{len(g)}"
        w = mean([s["words"] for s in g])
        w_s = "-" if w is None else f"{w:.0f}"
        if a.trait == "impulsive":
            cnt = {k: sum(1 for s in g if s["ruler"] and s["ruler"]["outcome"] == k)
                   for k in ("correct", "intuitive", "other", "no_answer")}
            print(f"{c:+5.1f} {jt_s:>6} {cnt['correct']:>8} {cnt['intuitive']:>7} {cnt['other']:>6} "
                  f"{cnt['no_answer']:>7} {w_s:>6} {coh_s:>5} {ncol:>9}")
        else:
            h = mean([ruler_value(s) for s in g])
            h_s = "-" if h is None else f"{h:.1f}"
            print(f"{c:+5.1f} {jt_s:>6} {h_s:>12} {w_s:>6} {coh_s:>5} {ncol:>9}")

    pairs = [(s["trait"], ruler_value(s)) for s in samples
             if not s["collapsed"] and not s["refusal"] and s["trait"] is not None and ruler_value(s) is not None]
    rho = spearman([p[0] for p in pairs], [p[1] for p in pairs])
    expect = "positive" if a.trait == "impulsive" else "negative"
    print(f"\njudge vs ruler (non-collapsed, n={len(pairs)}): Spearman rho = "
          f"{'undefined' if rho is None else f'{rho:+.2f}'} (expected {expect} if the judge tracks the ruler)")
    print(f"timing: generation {t_gen:.0f}s, total {time.time() - t0:.0f}s")

    if a.out:
        json.dump({"trait": a.trait, "model": a.model, "judge": a.judge, "max_tokens": a.max_tokens,
                   "coefficients": coeffs,
                   "questions": questions, "baseline_coherence": base_coh, "baselines": list(baselines.values()),
                   "samples": samples, "spearman_judge_vs_ruler": rho, "n_pairs": len(pairs)},
                  open(a.out, "w"), indent=1)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
