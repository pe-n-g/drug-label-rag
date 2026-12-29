"""Generate architecture / data-flow / risk-grading diagrams for the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BLUE = "#e8f1ff"
BLUE_EDGE = "#2f6fb3"
GREEN = "#e8f6ee"
GREEN_EDGE = "#2f8f5b"
ORANGE = "#fff2df"
ORANGE_EDGE = "#c47a12"
GREY = "#f2f4f7"
GREY_EDGE = "#667085"


def box(ax, x, y, w, h, text, face=BLUE, edge=BLUE_EDGE, fs=10, bold=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                           linewidth=1.2, facecolor=face, edgecolor=edge)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)
    return (x, y, w, h)


def arrow(ax, a, b, color=GREY_EDGE, style="-|>", ls="-", rad=0.0, lw=1.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, linewidth=lw,
                                 color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def diagram_architecture():
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.965, "图 4.1 药品说明书证据问答与风险分级系统总体架构", ha="center", va="center", fontsize=16, fontweight="bold")

    ax.text(0.02, 0.895, "用户交互层", fontsize=12, fontweight="bold", color=BLUE_EDGE)
    box(ax, 0.05, 0.78, 0.27, 0.10, "普通读者 / 学生\n（用药科普查询）", face=GREY, edge=GREY_EDGE)
    box(ax, 0.37, 0.78, 0.58, 0.10,
        "Streamlit 界面：选择/上传说明书 · 示例问题 · 风险徽标 · 原文依据（章节/页码/引文）· 免责声明",
        face=BLUE, edge=BLUE_EDGE, fs=10.5)
    arrow(ax, (0.32, 0.83), (0.37, 0.83))

    ax.text(0.02, 0.705, "RAG 服务层", fontsize=12, fontweight="bold", color=GREEN_EDGE)
    ys, hs = 0.54, 0.13
    xs = [0.035, 0.23, 0.425, 0.62, 0.815]
    widths = [0.17, 0.17, 0.17, 0.17, 0.15]
    texts = [
        "混合检索\nBM25 + BGE 向量\nRRF 融合 top-5",
        "约束生成\nDeepSeek 结构化 JSON\nstatus / answer / evidence",
        "引用校验\n逐字引文匹配\n页码 + 章节一致性",
        "风险分级\nL3 / L2 / L1 / NA\n证据措辞规则映射",
        "拒答与输出\n未提及/越界拒答\n固定免责声明",
    ]
    for x, w, t in zip(xs, widths, texts):
        box(ax, x, ys, w, hs, t, face=GREEN, edge=GREEN_EDGE, fs=9)
    for i in range(4):
        arrow(ax, (xs[i] + widths[i], ys + hs / 2), (xs[i + 1], ys + hs / 2))
    arrow(ax, (0.66, 0.78), (0.66, 0.67), color=GREY_EDGE)  # UI to output
    arrow(ax, (0.50, 0.78), (0.115, 0.67), color=GREY_EDGE, rad=-0.15)  # UI question to retrieval

    ax.text(0.02, 0.475, "语料与索引层", fontsize=12, fontweight="bold", color=ORANGE_EDGE)
    box(ax, 0.04, 0.29, 0.18, 0.12, "说明书 PDF\n8 份公开中文标签\n（manifest 记录版本/SHA-256）", face=ORANGE, edge=ORANGE_EDGE, fs=9)
    box(ax, 0.26, 0.29, 0.18, 0.12, "逐页解析\npypdf 文本提取\n页码行清理/空白归一", face=ORANGE, edge=ORANGE_EDGE, fs=9)
    box(ax, 0.48, 0.29, 0.18, 0.12, "章节识别\n正则识别【章节】\n过滤行内交叉引用", face=ORANGE, edge=ORANGE_EDGE, fs=9)
    box(ax, 0.70, 0.29, 0.12, 0.12, "两种切分\nfixed / section\n（按页保持）", face=ORANGE, edge=ORANGE_EDGE, fs=9)
    box(ax, 0.84, 0.29, 0.13, 0.12, "索引\nBGE 向量索引\nBM25 词项索引", face=ORANGE, edge=ORANGE_EDGE, fs=9)
    for i in range(4):
        left = [0.22, 0.44, 0.66, 0.82][i]
        right = [0.26, 0.48, 0.70, 0.84][i]
        arrow(ax, (left, 0.35), (right, 0.35), color=GREY_EDGE)
    arrow(ax, (0.90, 0.41), (0.12, 0.54), color=GREY_EDGE, ls="--", rad=0.15)

    ax.text(0.02, 0.235, "评测与安全合规层", fontsize=12, fontweight="bold", color=GREY_EDGE)
    box(ax, 0.04, 0.07, 0.27, 0.11, "60 题金标准集\n48 可回答（含 8 跨说明书）\n6 未提及 + 6 个体化/越界", face=GREY, edge=GREY_EDGE, fs=9.5)
    box(ax, 0.36, 0.07, 0.29, 0.11, "四配置消融与统计\nB0 / B1 / P1 / P2\n重复运行 · 配对检验 · 人工复核", face=GREY, edge=GREY_EDGE, fs=9.5)
    box(ax, 0.70, 0.07, 0.27, 0.11, "安全边界与免责声明\n仅科普参考 · 不能替代医生诊断\n不提供个体化用药决定", face=GREY, edge=GREY_EDGE, fs=9.5)
    arrow(ax, (0.18, 0.18), (0.46, 0.54), color=GREY_EDGE, ls=":", rad=0.25)
    arrow(ax, (0.50, 0.18), (0.60, 0.54), color=GREY_EDGE, ls=":", rad=0.1)
    arrow(ax, (0.83, 0.18), (0.88, 0.54), color=GREY_EDGE, ls=":", rad=-0.1)

    fig.savefig(FIG / "fig4_1_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def diagram_dataflow():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.95, "图 4.2 数据流与问答流程", ha="center", va="center", fontsize=16, fontweight="bold")

    ax.text(0.02, 0.84, "离线建库", fontsize=12, fontweight="bold", color=ORANGE_EDGE)
    flow = [
        (0.03, "说明书 PDF\n（8 份）", 0.12),
        (0.18, "逐页解析\n文本/页码", 0.12),
        (0.33, "章节识别\n【适应症】…", 0.12),
        (0.48, "两种切分\nfixed / section", 0.14),
        (0.65, "向量化 / BM25\n建索引", 0.14),
        (0.82, "索引文件\nchunks + embeddings", 0.15),
    ]
    for x, t, w in flow:
        box(ax, x, 0.62, w, 0.14, t, face=ORANGE, edge=ORANGE_EDGE, fs=9.5)
    for i in range(5):
        arrow(ax, (flow[i][0] + flow[i][2], 0.69), (flow[i + 1][0], 0.69))

    ax.text(0.02, 0.51, "在线问答", fontsize=12, fontweight="bold", color=GREEN_EDGE)
    flow2 = [
        (0.03, "用户问题\n（中文）", 0.12),
        (0.18, "混合检索\ntop-5 证据片段", 0.14),
        (0.35, "约束生成\nDeepSeek JSON", 0.14),
        (0.52, "引文校验\nquote / cite / page", 0.15),
        (0.70, "风险分级\n+ 拒答", 0.12),
        (0.85, "回答 + 免责声明\n（界面展示）", 0.13),
    ]
    for x, t, w in flow2:
        box(ax, x, 0.28, w, 0.14, t, face=GREEN, edge=GREEN_EDGE, fs=9.5)
    for i in range(5):
        arrow(ax, (flow2[i][0] + flow2[i][2], 0.35), (flow2[i + 1][0], 0.35))
    arrow(ax, (0.90, 0.62), (0.25, 0.42), color=GREY_EDGE, ls="--", rad=0.1)
    # feedback loops
    arrow(ax, (0.53, 0.20), (0.25, 0.27), color=ORANGE_EDGE, ls=":", rad=-0.2, style="<|-")
    ax.text(0.40, 0.10, "引文/页码校验失败 → 一次修复；仍失败 → 安全降级（不输出具体结论）", fontsize=9.5, color=ORANGE_EDGE, ha="center")
    ax.text(0.50, 0.02, "检索层只使用所选说明书的片段；生成层只在证据基础上作答；风险层将 NA 与“安全”严格区分。",
            fontsize=9.5, color=GREY_EDGE, ha="center")
    fig.savefig(FIG / "fig4_2_dataflow.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def diagram_risk():
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.95, "图 7.1 证据约束的风险分级与引用校验流程", ha="center", va="center", fontsize=16, fontweight="bold")
    steps = [
        (0.05, 0.63, 0.20, 0.14, "1. 检索证据\nBM25 + BGE + RRF\n（只取所选说明书）", GREEN, GREEN_EDGE),
        (0.30, 0.63, 0.20, 0.14, "2. 大模型结构化输出\nstatus / answer /\nevidence{cite, quote}", BLUE, BLUE_EDGE),
        (0.55, 0.63, 0.20, 0.14, "3. 程序校验\nquote 逐字在片段中\ncite/page/章节一致", ORANGE, ORANGE_EDGE),
        (0.80, 0.63, 0.17, 0.14, "4. 逐条定级\n措辞规则→L3/L2/L1\n尚不明确→NA", GREEN, GREEN_EDGE),
        (0.55, 0.30, 0.20, 0.13, "5. 汇总最高档\nL3 > L2 > L1\nNA 不解释为安全", GREEN, GREEN_EDGE),
        (0.80, 0.30, 0.17, 0.13, "6. 输出\n回答 + 引文/页码\n+ 固定免责声明", BLUE, BLUE_EDGE),
    ]
    for x, y, w, h, t, f, e in steps:
        box(ax, x, y, w, h, t, face=f, edge=e, fs=9)
    arrow(ax, (0.25, 0.70), (0.30, 0.70))
    arrow(ax, (0.50, 0.70), (0.55, 0.70))
    arrow(ax, (0.75, 0.70), (0.80, 0.70))
    arrow(ax, (0.885, 0.63), (0.65, 0.43), rad=-0.1)
    arrow(ax, (0.75, 0.365), (0.80, 0.365))

    box(ax, 0.06, 0.30, 0.26, 0.13, "校验失败\n一次修复仍失败\n→ 安全降级/拒答", face=ORANGE, edge=ORANGE_EDGE, fs=9.5)
    arrow(ax, (0.55, 0.63), (0.30, 0.43), color=ORANGE_EDGE, ls="--", rad=-0.1)
    box(ax, 0.06, 0.06, 0.42, 0.13, "status=not_mentioned：无相关原文，evidence 为空，risk=NA\n→ 回答“未提及、无法判断，请咨询医师/药师”", face=GREY, edge=GREY_EDGE, fs=9.5)
    box(ax, 0.54, 0.06, 0.40, 0.13, "status=refuse：个体化/个人剂量/诊断问题\n→ 不替用户下结论，建议咨询医师或药师", face=GREY, edge=GREY_EDGE, fs=9.5)
    ax.text(0.5, 0.235, "所有输出（包括拒答）均附带固定免责声明；急症/过量/严重过敏在开头提示立即就医。", ha="center", fontsize=9.5, color=GREY_EDGE)
    fig.savefig(FIG / "fig7_1_risk_pipeline.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    diagram_architecture()
    diagram_dataflow()
    diagram_risk()
    print("diagrams written to", FIG)
