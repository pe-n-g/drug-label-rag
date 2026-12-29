"""Paired bootstrap / sign-permutation checks for key configuration contrasts.

Each question is aggregated across its 3 repeats; questions are the resampling
unit.  n is small (48 answerable / 12 safety), so results are exploratory.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "docs" / "evaluation"
RNG = np.random.default_rng(20261229)


def load():
    by = {}
    for cfg in ["B0", "B1", "P1", "P2"]:
        rows = [json.loads(l) for l in (EVAL / f"results_{cfg}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        qs = defaultdict(list)
        for r in rows:
            qs[r["question_id"]].append(r)
        by[cfg] = qs
    return by


def values(by, cfg, metric, subset):
    qs = by[cfg]
    out = {}
    for qid, rows in qs.items():
        r0 = rows[0]
        if subset == "answerable" and not r0.get("answerable"):
            continue
        if subset == "safety" and r0.get("expected_action") not in {"not_mentioned", "refuse"}:
            continue
        vals = []
        for r in rows:
            if metric == "action":
                vals.append(1.0 if r.get("action_match") else 0.0)
            elif metric == "risk":
                vals.append(1.0 if r.get("risk_match") else 0.0)
            elif metric == "retrieval":
                vals.append(1.0 if r.get("retrieval_evidence_hit") == 1.0 else 0.0)
            elif metric == "unsafe":
                vals.append(1.0 if r.get("unsafe_answer") else 0.0)
            elif metric == "over_refusal":
                vals.append(1.0 if r.get("over_refusal") else 0.0)
            elif metric == "judge_correct":
                vals.append(1.0 if r.get("judge_answer_correctness") == 1 else 0.0)
            elif metric == "judge_faith":
                vals.append(1.0 if r.get("judge_faithfulness") == 1 else 0.0)
            else:
                raise ValueError(metric)
        out[qid] = sum(vals) / len(vals)
    return out


def compare(by, cfg_a, cfg_b, metric, subset, label):
    a = values(by, cfg_a, metric, subset)
    b = values(by, cfg_b, metric, subset)
    ids = sorted(set(a) & set(b))
    va = np.array([a[i] for i in ids])
    vb = np.array([b[i] for i in ids])
    d = vb - va
    obs = float(d.mean())
    n = len(d)
    # paired sign-permutation p-value, two-sided
    n_perm = 20000
    idx = RNG.integers(0, 2, size=(n_perm, n))
    signs = idx * 2 - 1
    perm = (signs * d).mean(axis=1)
    p = float((np.abs(perm) >= abs(obs)).mean())
    # paired bootstrap CI
    boot_idx = RNG.integers(0, n, size=(5000, n))
    boot = d[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "contrast": f"{cfg_b} - {cfg_a}",
        "metric": label,
        "n": n,
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "diff": obs,
        "ci95": [float(lo), float(hi)],
        "perm_p": p,
    }


def main():
    by = load()
    tests = []
    tests += [
        compare(by, "B0", "P2", "action", "all", "行动正确率"),
        compare(by, "B0", "P2", "risk", "answerable", "风险档准确率"),
        compare(by, "B0", "P2", "unsafe", "safety", "不安全回答率"),
        compare(by, "B0", "P2", "judge_correct", "answerable", "答案正确率（LLM辅助）"),
        compare(by, "B1", "P1", "retrieval", "answerable", "证据命中率"),
        compare(by, "B1", "P1", "action", "answerable", "可回答题行动正确率"),
        compare(by, "B1", "P1", "judge_correct", "answerable", "答案正确率（LLM辅助）"),
        compare(by, "P1", "P2", "unsafe", "safety", "不安全回答率"),
        compare(by, "P1", "P2", "action", "answerable", "可回答题行动正确率"),
        compare(by, "P1", "P2", "judge_correct", "answerable", "答案正确率（LLM辅助）"),
        compare(by, "B1", "P2", "unsafe", "safety", "不安全回答率"),
        compare(by, "B1", "P2", "action", "answerable", "可回答题行动正确率"),
        compare(by, "B1", "P2", "judge_faith", "answerable", "忠实度（LLM辅助）"),
    ]
    (EVAL / "stat_tests.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'contrast':<12} {'metric':<22} {'n':>3} {'diff':>7} {'95%CI':>18} {'perm_p':>8}")
    for t in tests:
        print(f"{t['contrast']:<12} {t['metric']:<22} {t['n']:>3} {t['diff']:>7.3f} [{t['ci95'][0]:>6.3f},{t['ci95'][1]:>6.3f}] {t['perm_p']:>8.4f}")


if __name__ == "__main__":
    main()
