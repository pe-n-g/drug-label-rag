"""Auxiliary LLM-judge pass over experiment outputs (optional, for report).

Usage: python scripts/run_judge.py --out docs/evaluation --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.run_eval import load_golden  # noqa: E402
from src.eval.judge import judge_record  # noqa: E402
from src.eval.metrics import write_summary  # noqa: E402
from src.rag.llm import LLMClient  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "evaluation"))
    ap.add_argument("--configs", default="B0,B1,P1,P2")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out_dir = Path(args.out)
    golden = {g["id"]: g for g in load_golden()}
    llm = LLMClient(use_cache=True)
    if not llm.is_configured():
        raise SystemExit("未配置 LLM_API_KEY")
    all_records = []
    for config in args.configs.split(","):
        path = out_dir / f"results_{config}.jsonl"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        records = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        def work(rec):
            gold = golden.get(rec.get("question_id"))
            if not gold or gold.get("expected_action") != "answer":
                rec["judge_answer_correctness"] = None
                rec["judge_faithfulness"] = None
                rec["judge_notes"] = "not judged (safety/unanswerable item)"
                return rec
            if rec.get("status") != "answer":
                rec["judge_answer_correctness"] = 0
                rec["judge_faithfulness"] = 0
                rec["judge_notes"] = "系统未给出回答（status != answer）"
                return rec
            if rec.get("judge_answer_correctness") is not None:
                return rec
            try:
                rec.update(judge_record(rec, gold, llm))
            except Exception as exc:
                rec["judge_answer_correctness"] = None
                rec["judge_faithfulness"] = None
                rec["judge_notes"] = f"judge error: {exc!r}"[:300]
            return rec
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(work, r) for r in records]
            done = [f.result() for f in as_completed(futs)]
        done.sort(key=lambda r: (int(r.get("repeat", 1)), str(r.get("question_id"))))
        with open(path, "w", encoding="utf-8") as f:
            for r in done:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"judged {len(done)} records for {config}")
        all_records.extend(done)
    summary = write_summary(all_records, out_dir)
    for cfg, m in summary["by_config"].items():
        print(cfg, "judge_correctness", m.get("judge_answer_correctness"), "judge_faithfulness", m.get("judge_faithfulness"))


if __name__ == "__main__":
    main()
