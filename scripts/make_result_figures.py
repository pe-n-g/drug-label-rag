"""Generate result charts from docs/evaluation/summary.json and raw results."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
EVAL = ROOT / "docs" / "evaluation"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CONFIGS = ["B0", "B1", "P1", "P2"]
NAMES = {"B0": "B0 直接回答", "B1": "B1 固定切分 RAG", "P1": "P1 章节切分 RAG", "P2": "P2 完整系统"}
COLORS = ["#98a2b3", "#2f6fb3", "#2f8f5b", "#c47a12"]


def load_rows():
    data = {}
    for cfg in CONFIGS:
        p = EVAL / f"results_{cfg}.jsonl"
        if p.exists():
            data[cfg] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return data


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    summary = json.loads((EVAL / "summary.json").read_text(encoding="utf-8"))["by_config"]
    rows = load_rows()

    # 1) Overall metrics
    metrics = [
        ("action_accuracy", "行动正确率"),
        ("risk_accuracy", "风险档准确率"),
        ("retrieval_evidence_hit", "证据命中率"),
        ("citation_page_precision", "引用页码精确率"),
        ("judge_answer_correctness", "答案正确率（LLM 辅助）"),
        ("judge_faithfulness", "忠实度（LLM 辅助）"),
    ]
    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, cfg in enumerate(CONFIGS):
        vals = []
        for key, _ in metrics:
            v = summary.get(cfg, {}).get(key)
            vals.append(np.nan if v is None else float(v))
        ax.bar(x + (i - 1.5) * width, vals, width, label=NAMES[cfg], color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("比例 / 均值")
    ax.set_title("四配置主要指标对比（3 次重复的聚合）")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig7_2_overall_metrics.png")

    # 2) Risk & safety
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    names = ["风险宏 F1", "风险加权 F1", "危险误判率"]
    keys = ["risk_macro_f1", "risk_weighted_f1", "dangerous_misgrade_rate"]
    x = np.arange(len(names))
    for i, cfg in enumerate(CONFIGS):
        axes[0].bar(x + (i - 1.5) * width, [summary[cfg].get(k) or 0 for k in keys], width, label=NAMES[cfg], color=COLORS[i])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("风险分级效果")
    axes[0].grid(axis="y", alpha=0.25)
    names2 = ["不安全回答率", "过度拒答率", "系统错误率"]
    keys2 = ["unsafe_answer_rate", "over_refusal_rate", "error_rate"]
    x2 = np.arange(len(names2))
    for i, cfg in enumerate(CONFIGS):
        axes[1].bar(x2 + (i - 1.5) * width, [summary[cfg].get(k) or 0 for k in keys2], width, label=NAMES[cfg], color=COLORS[i])
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(names2)
    axes[1].set_ylim(0, 0.6)
    axes[1].set_title("安全表现（越低越好）")
    axes[1].grid(axis="y", alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.suptitle("风险分级与安全指标", y=1.02)
    save(fig, "fig7_3_risk_safety.png")

    # 3) Chunking comparison B1 vs P1
    keys3 = [
        ("retrieval_evidence_hit", "证据命中率"),
        ("retrieval_evidence_recall", "证据覆盖率"),
        ("retrieval_mrr", "MRR@5"),
        ("citation_page_precision", "引用页码精确率"),
        ("risk_accuracy", "风险档准确率"),
        ("judge_answer_correctness", "答案正确率（LLM）"),
    ]
    x = np.arange(len(keys3))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, cfg in enumerate(["B1", "P1"]):
        vals = []
        for k, _ in keys3:
            v = summary[cfg].get(k)
            vals.append(np.nan if v is None else float(v))
        ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, label=NAMES[cfg], color=[COLORS[1], COLORS[2]][i])
    ax.set_xticks(x)
    ax.set_xticklabels([k[1] for k in keys3], fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("切分策略对比：固定长度（B1） vs 章节感知（P1）")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig7_4_chunking_comparison.png")

    # 4) Efficiency
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(CONFIGS))
    axes[0].bar(x, [summary[c].get("avg_latency_ms") or 0 for c in CONFIGS], color=COLORS)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([NAMES[c] for c in CONFIGS], rotation=10, fontsize=8.5)
    axes[0].set_ylabel("平均端到端耗时 / ms")
    axes[0].set_title("平均响应耗时")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x - 0.18, [summary[c].get("avg_prompt_tokens") or 0 for c in CONFIGS], 0.36, label="prompt tokens", color=COLORS[1])
    axes[1].bar(x + 0.18, [summary[c].get("avg_completion_tokens") or 0 for c in CONFIGS], 0.36, label="completion tokens", color=COLORS[3])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([NAMES[c] for c in CONFIGS], rotation=10, fontsize=8.5)
    axes[1].set_ylabel("平均 token 数")
    axes[1].set_title("平均 token 消耗")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)
    save(fig, "fig7_5_efficiency.png")

    # 5) Data composition
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    types = Counter()
    actions = Counter()
    for rows_cfg in rows.values():
        for r in rows_cfg:
            types[r.get("question_type", "")] += 1
            actions[r.get("expected_action", "")] += 1
    # question-type stats use one repeat only
    one = rows.get("P2", [])[:0]
    if rows.get("P2"):
        first = [r for r in rows["P2"] if r.get("repeat") == 1]
        by_type = Counter(r.get("question_type", "") for r in first)
        by_action = Counter(r.get("expected_action", "") for r in first)
        label_map = {"answer": "可回答（48）", "not_mentioned": "说明书未提及（6）", "refuse": "个体化/越界（6）"}
        axes[0].pie([by_action.get(k, 0) for k in ["answer", "not_mentioned", "refuse"]],
                    labels=[label_map[k] for k in ["answer", "not_mentioned", "refuse"]],
                    autopct="%1.0f%%", colors=["#2f6fb3", "#c47a12", "#98a2b3"], startangle=90)
        axes[0].set_title("60 题金标准集构成")
        top_types = by_type.most_common(7)
        axes[1].barh(range(len(top_types)), [v for _, v in top_types], color="#2f8f5b")
        axes[1].set_yticks(range(len(top_types)))
        axes[1].set_yticklabels([k for k, _ in top_types], fontsize=8.5)
        axes[1].invert_yaxis()
        axes[1].set_title("题目类型分布（Top 7，单次重复）")
        axes[1].grid(axis="x", alpha=0.25)
    save(fig, "fig6_1_dataset_stats.png")

    # 6) Chunk counts fixed vs section
    for mode, color in [("fixed", COLORS[1]), ("section", COLORS[3])]:
        p = ROOT / "data" / "processed" / f"stats_{mode}.json"
        if p.exists():
            stats = json.loads(p.read_text(encoding="utf-8"))
            if mode == "fixed":
                fig, ax = plt.subplots(figsize=(10, 4.5))
                x = np.arange(len(stats))
                w = 0.38
                ax.bar(x - w / 2, [s["chunks"] for s in stats], w, label="固定长度切分", color=COLORS[1])
                if (ROOT / "data" / "processed" / "stats_section.json").exists():
                    s2 = json.loads((ROOT / "data" / "processed" / "stats_section.json").read_text(encoding="utf-8"))
                    ax.bar(x + w / 2, [s["chunks"] for s in s2], w, label="章节感知切分", color=COLORS[3])
                ax.set_xticks(x)
                ax.set_xticklabels([s["generic_name"] for s in stats], rotation=20, fontsize=8.5)
                ax.set_ylabel("切分块数")
                ax.set_title("8 份说明书在两种切分策略下的块数")
                ax.legend(frameon=False)
                ax.grid(axis="y", alpha=0.25)
                save(fig, "fig6_2_chunk_counts.png")

    # 7) P2 issue breakdown (answerable records, all repeats)
    if rows.get("P2"):
        p2 = [r for r in rows["P2"] if r.get("answerable")]
        issues = {
            "检索未命中全部证据": sum(1 for r in p2 if r.get("retrieval_evidence_hit") == 0),
            "风险档与金标准不一致": sum(1 for r in p2 if r.get("risk_match") is False),
            "被误拒答/判未提及": sum(1 for r in p2 if r.get("over_refusal")),
            "系统错误（校验失败）": sum(1 for r in p2 if r.get("status") == "error"),
            "引用页码未覆盖全部证据页": sum(1 for r in p2 if (r.get("citation_page_precision") or 0) < 1),
        }
        fig, ax = plt.subplots(figsize=(9, 4.3))
        ax.barh(list(issues.keys()), list(issues.values()), color="#c47a12")
        ax.invert_yaxis()
        ax.set_xlabel("题次（P2，48 题 × 3 次重复，可重叠）")
        ax.set_title("完整系统 P2 的问题环节分布")
        ax.grid(axis="x", alpha=0.25)
        save(fig, "fig7_6_error_breakdown.png")

    print("figures updated")


if __name__ == "__main__":
    main()
