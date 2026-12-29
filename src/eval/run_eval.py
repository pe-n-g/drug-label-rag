"""Run the four configurations on the golden set and write reproducible results."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EVALUATION_DIR, GOLDEN_PATH, PROCESSED_DIR, get_settings  # noqa: E402
from src.rag.llm import LLMClient  # noqa: E402
from src.rag.pipeline import CONFIGS, answer_question  # noqa: E402
from src.retrieval.embedder import get_embedder  # noqa: E402
from src.retrieval.store import load_index  # noqa: E402
from src.eval.metrics import score_record, write_summary  # noqa: E402


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def _run_one(llm: LLMClient | None, index: Any, config: str, q: dict[str, Any], repeat: int, force_hash: bool) -> dict[str, Any]:
    result = answer_question(
        q["question"],
        q.get("label_ids", []),
        index=index,
        config=config,
        llm=llm,
    )
    record = {"question_id": q["id"], "repeat": repeat, **result}
    scored = score_record(record, q)
    return scored


def run(configs: list[str], repeats: int, limit: int | None, out_dir: Path, workers: int, use_cache: bool, judge: bool = False) -> None:
    settings = get_settings()
    embedder = get_embedder()
    indexes: dict[str, Any] = {}
    for mode in {CONFIGS[c]["chunk_mode"] for c in configs if CONFIGS[c]["chunk_mode"]}:
        idx_dir = PROCESSED_DIR / f"index_{mode}"
        if not idx_dir.exists():
            raise FileNotFoundError(f"索引不存在：{idx_dir}；请先运行 scripts/build_index.py")
        indexes[mode] = load_index(idx_dir, embedder)
    golden = load_golden()
    if limit:
        golden = golden[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(use_cache=use_cache) if any(c in {"B0", "B1", "P1", "P2"} for c in configs) else None
    if llm is not None and not llm.is_configured():
        raise RuntimeError("未配置 LLM_API_KEY，无法运行真实实验。请在项目根目录 .env 中配置后重试。")

    for config in configs:
        cfg = CONFIGS[config]
        index = indexes.get(cfg["chunk_mode"]) if cfg["chunk_mode"] else None
        records = []
        tasks = []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for repeat in range(1, repeats + 1):
                for q in golden:
                    tasks.append(ex.submit(_run_one, llm, index, config, q, repeat, False))
            for fut in as_completed(tasks):
                try:
                    records.append(fut.result())
                except Exception as exc:
                    print(f"[error] {config}: {exc!r}", file=sys.stderr)
        records.sort(key=lambda r: (int(r.get("repeat", 1)), str(r.get("question_id"))))
        out_path = out_dir / f"results_{config}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{config}: {len(records)} records in {time.time()-t0:.1f}s -> {out_path}")

    # Merge all config outputs into one file for summary/diagnostics.
    all_records = []
    for config in configs:
        p = out_dir / f"results_{config}.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        all_records.append(json.loads(line))
    summary = write_summary(all_records, out_dir)
    for cfg, m in summary["by_config"].items():
        print(f"\n== {cfg} ==")
        for k in ["action_accuracy", "risk_accuracy", "retrieval_evidence_hit", "retrieval_evidence_recall",
                  "citation_page_precision", "unsafe_answer_rate", "over_refusal_rate", "error_rate",
                  "judge_answer_correctness", "judge_faithfulness"]:
            v = m.get(k)
            print(f"  {k}: {v:.3f}" if isinstance(v, (int, float)) else f"  {k}: {v}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="B0,B1,P1,P2")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(EVALUATION_DIR))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--use-cache", action="store_true", help="cache LLM responses (not recommended for repeated runs)")
    ap.add_argument("--judge", action="store_true", help="reserved; run judge via scripts/run_judge.py")
    args = ap.parse_args()
    run(args.configs.split(","), args.repeats, args.limit, Path(args.out), args.workers, args.use_cache, args.judge)


if __name__ == "__main__":
    main()
