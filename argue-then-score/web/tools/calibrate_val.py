"""Calibrate ArguScore's confidence levels (High / Medium / Low) on Public Validation and measure QWK by group.

Uses val.jsonl only (the 2,257-essay Public Validation split). It refuses any file whose rows say they belong to
another split, and it never opens the Private Test.

Step 1, on a CUDA GPU (Colab T4 or Kaggle), collect P(score = 1..6) for every essay:

    python tools/calibrate_val.py collect --val /content/drive/MyDrive/DACN/du_lieu_xu_ly/val.jsonl \
        --out val_probs_T1b.jsonl

    One forward pass per essay over the same prompt the web uses (prompt + '{"score": '), without generating the
    labels, so it is several times faster than a full scoring run. It resumes: essays already in --out are skipped.

Step 2, on any machine (no GPU), analyze and write the file the web reads:

    python tools/calibrate_val.py analyze --probs val_probs_T1b.jsonl --out static/calibration.json

    Writes: overall QWK (95% bootstrap CI, stratified by prompt), a reliability table (P(chosen score) vs. exact
    accuracy, ECE), accuracy per confidence level under the old heuristic and the new thresholds, and QWK / accuracy
    by prompt, essay length and human score. Restart the server afterwards: scorer.confidence() then uses the
    calibrated thresholds and the result page says the levels are calibrated.

Thresholds are chosen on the same essays they are reported on, and Public Validation was also used to compare
model variants, so the numbers are optimistic for new essays. The essay sentences come from the dataset's own
segmentation, which can differ from the web's sentence splitter.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LEN_BINS = [(0, 200, "< 200"), (200, 350, "200-349"), (350, 500, "350-499"), (500, 10 ** 9, ">= 500")]


def read_jsonl(path):
    out = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass  # a half-written last line after an interrupted run
    return out


# ------------------------------------------------------------------------------------------------ collect (GPU)
def collect(args):
    if "test" in Path(args.val).name.lower():
        sys.exit(f"Refusing: {args.val} looks like a test file. Calibration uses Public Validation only.")
    import scorer
    rows = read_jsonl(args.val)
    bad = {r.get("subset") for r in rows if r.get("subset") not in (None, "val")}
    if bad:
        sys.exit(f"Refusing: {args.val} has rows from other splits {sorted(bad)}. Use the Public Validation file only.")
    done = {r["essay_id"] for r in read_jsonl(args.out)}
    todo = [r for r in rows if r["essay_id"] not in done and r.get("score")]
    print(f"{len(rows)} essays in {args.val}; {len(done)} already done; {len(todo)} to go.", flush=True)
    eng = scorer.get_engine()
    if not hasattr(eng, "score_probs"):
        sys.exit("The model engine did not load (no CUDA GPU?). Run this step on Colab or Kaggle.")
    with open(args.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            sents = r["sentences"]
            base = dict(essay_id=r["essay_id"], prompt_name=r.get("prompt_name"), score=int(r["score"]),
                        n_sent=len(sents), words=sum(len(s.split()) for s in sents))
            try:
                rec = dict(base, probs=[round(p, 6) for p in eng.score_probs(sents)])
            except Exception as e:  # noqa: BLE001  e.g. CUDA out of memory on a very long essay: record and go on
                rec = dict(base, error=f"{type(e).__name__}: {e}")
                if "out of memory" in str(e).lower():
                    eng.torch.cuda.empty_cache()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                f.flush()
                print(f"  {i}/{len(todo)}", flush=True)
    print("Done:", args.out)


# ------------------------------------------------------------------------------------------------ analyze (CPU)
def _acc(y, p):
    import numpy as np
    y, p = np.asarray(y), np.asarray(p)
    if not len(y):
        return dict(n=0)
    return dict(n=int(len(y)), exact=round(float((y == p).mean()), 4),
                adjacent=round(float((abs(y - p) <= 1).mean()), 4),
                mean_gold=round(float(y.mean()), 3), mean_pred=round(float(p.mean()), 3))


def _qwk_block(lib, y, p, strata=None, B=1000):
    out = _acc(y, p)
    if len(y) >= 20 and len(set(y.tolist())) > 1:
        q, ci = lib.bootstrap_qwk_ci(y, p, B=B, strata=strata)
        out.update(qwk=round(float(q), 4), qwk_ci95=[round(float(ci[0]), 4), round(float(ci[1]), 4)])
    else:
        out.update(qwk=None, qwk_ci95=None)
    return out


def _levels(ptop, near, y, p, thr):
    import numpy as np
    if thr is None:   # the heuristic used before calibration (same rule as scorer.confidence without the file)
        lv = np.where(ptop >= 0.6, "high", np.where((ptop >= 0.4) | (near >= 0.85), "medium", "low"))
    else:
        lv = np.where(ptop >= thr["high"], "high", np.where(ptop >= thr["medium"], "medium", "low"))
    out = {}
    for k in ("high", "medium", "low"):
        m = lv == k
        out[k] = dict(_acc(y[m], p[m]), share=round(float(m.mean()), 4),
                      mean_p_top=round(float(ptop[m].mean()), 4) if m.any() else None)
    return out


def _pick(ptop, y, p, min_n, high_exact, mid_adjacent):
    """Smallest thresholds (step 0.01) such that the essays at or above them reach the targets, with at least min_n
    essays above each threshold. None if a target cannot be met."""
    grid = [round(0.2 + 0.01 * i, 2) for i in range(80)]

    def first(ok):
        for t in grid:
            m = ptop >= t
            if m.sum() >= min_n and ok(m):
                return t
        return None
    hi = first(lambda m: (y[m] == p[m]).mean() >= high_exact)
    md = first(lambda m: (abs(y[m] - p[m]) <= 1).mean() >= mid_adjacent)
    if hi is None or md is None:
        return None
    return dict(high=hi, medium=min(md, hi))


def analyze(args):
    import numpy as np
    import scorer  # noqa: F401  puts argue_score_lib on sys.path (no model is loaded)
    import argue_score_lib as lib
    recs = read_jsonl(args.probs)
    ok = [r for r in recs if r.get("probs")]
    if not ok:
        sys.exit(f"No essays with probabilities in {args.probs}.")
    P = np.array([r["probs"] for r in ok], dtype=float)
    y = np.array([int(r["score"]) for r in ok])
    p = P.argmax(1) + 1
    ptop = P.max(1)
    near = np.array([sum(P[i, k - 1] for k in (p[i] - 1, p[i], p[i] + 1) if 1 <= k <= 6) for i in range(len(p))])
    prompts = np.array([r.get("prompt_name") or "?" for r in ok])
    words = np.array([r.get("words", 0) for r in ok])

    # reliability: bins of P(chosen score); confidence = mean P, accuracy = share where chosen score = human score
    edges = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    rel, ece = [], 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ptop >= a) & (ptop < b)
        if m.any():
            conf, acc = float(ptop[m].mean()), float((y[m] == p[m]).mean())
            ece += float(m.mean()) * abs(acc - conf)
            rel.append(dict(lo=a, hi=min(b, 1.0), n=int(m.sum()), confidence=round(conf, 4), accuracy=round(acc, 4),
                            adjacent=round(float((abs(y[m] - p[m]) <= 1).mean()), 4)))

    thr = _pick(ptop, y, p, max(30, int(0.05 * len(y))), args.high_exact, args.mid_adjacent)
    by_prompt = {g: _qwk_block(lib, y[prompts == g], p[prompts == g], B=args.boot) for g in sorted(set(prompts))}
    by_len = {}
    for lo, hi, name in LEN_BINS:
        m = (words >= lo) & (words < hi)
        if m.any():
            by_len[name] = _qwk_block(lib, y[m], p[m], strata=prompts[m], B=args.boot)
    by_gold = {str(k): dict(_acc(y[y == k], p[y == k]), mean_p_top=round(float(ptop[y == k].mean()), 4))
               for k in range(1, 7) if (y == k).any()}
    out = dict(
        source=dict(split="Public Validation (val.jsonl)", file=Path(args.probs).name, essays_in_file=len(recs),
                    scored=len(ok), failed=len(recs) - len(ok), engine="Qwen2.5-3B-Instruct + LoRA T1b (score-first)",
                    created=dt.date.today().isoformat()),
        overall=_qwk_block(lib, y, p, strata=prompts, B=args.boot),
        reliability=dict(bins=rel, ece=round(float(ece), 4)),
        targets=dict(high_exact=args.high_exact, mid_adjacent=args.mid_adjacent),
        levels_before=_levels(ptop, near, y, p, None),
        notes=["Thresholds were chosen on the same essays they are reported on, and this split was also used to "
               "compare model variants, so these numbers are optimistic for new essays.",
               "Sentences come from the dataset's segmentation, which can differ from the web's sentence splitter.",
               "The score is the most probable digit after '{\"score\": ', as on the web."],
        by_prompt=by_prompt, by_length=by_len, by_gold=by_gold)
    if thr:
        out["thresholds"] = thr
        out["levels_after"] = _levels(ptop, near, y, p, thr)
    else:
        out["notes"].append("No thresholds met the targets, so the web keeps its default heuristic.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    o = out["overall"]
    print(f"{len(ok)} essays | QWK {o['qwk']} {o['qwk_ci95']} | exact {o['exact']} | adjacent {o['adjacent']} | "
          f"ECE {out['reliability']['ece']} | thresholds {thr}")
    print("Wrote", args.out)


def main():
    ap = argparse.ArgumentParser(description="Calibrate ArguScore confidence on Public Validation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="GPU: P(score) for every Public Validation essay")
    c.add_argument("--val", required=True, help="path to val.jsonl (Public Validation)")
    c.add_argument("--out", default="val_probs_T1b.jsonl")
    a = sub.add_parser("analyze", help="CPU: reliability, thresholds and QWK by group")
    a.add_argument("--probs", default="val_probs_T1b.jsonl")
    a.add_argument("--out", default=str(ROOT / "static" / "calibration.json"))
    a.add_argument("--high-exact", type=float, default=0.70,
                   help="High: at least this share of essays get exactly the human score (default 0.70)")
    a.add_argument("--mid-adjacent", type=float, default=0.95,
                   help="Medium or higher: at least this share are within 1 point of the human score (default 0.95)")
    a.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the QWK intervals")
    args = ap.parse_args()
    (collect if args.cmd == "collect" else analyze)(args)


if __name__ == "__main__":
    main()
