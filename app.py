"""Streamlit demo: evidence-grounded Chinese drug-label Q&A with risk badges.

Run: streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import streamlit as st

from src.config import (
    CACHE_DIR,
    DISCLAIMER,
    EVAL_DATA_DIR,
    GOLDEN_PATH,
    LABELS_DIR,
    PROCESSED_DIR,
)
from src.corpus.chunking import make_chunks
from src.corpus.manifest import display_name, label_map, register_uploaded_label
from src.corpus.pdf_parser import parse_label
from src.rag.llm import LLMClient
from src.rag.pipeline import answer_question
from src.rag.risk import LEVEL_NAMES, normalize_level
from src.retrieval.embedder import get_embedder
from src.retrieval.hybrid import LocalIndex
from src.retrieval.store import load_index

st.set_page_config(page_title="药品说明书证据问答助手（科普版）", page_icon="💊", layout="wide")


def _load_cloud_secrets() -> None:
    """On Streamlit Community Cloud expose Secrets as the env vars config reads."""
    try:
        secrets = st.secrets
        for key in (
            "LLM_API_KEY",
            "LLM_BASE_URL",
            "LLM_MODEL",
            "LLM_TEMPERATURE",
            "MAX_TOKENS",
            "REQUEST_TIMEOUT",
            "TOP_K",
            "MAX_CONTEXT_CHARS",
            "EMBED_MODEL",
            "EMBED_DEVICE",
            "ALLOW_HASH_FALLBACK",
        ):
            if key in secrets and not os.getenv(key):
                os.environ[key] = str(secrets[key])
    except Exception:
        # No Streamlit secrets (local run) is the normal case.
        pass

CSS = """
<style>
.disclaimer-box {background:#fff7e6;border:1px solid #f0c36d;border-radius:8px;padding:10px 14px;color:#5c3b00;font-size:0.9rem;line-height:1.6;}
.badge {display:inline-block;padding:4px 10px;border-radius:999px;color:#fff;font-weight:600;font-size:0.85rem;margin-right:8px;}
.badge-L3 {background:#b42318;}
.badge-L2 {background:#b54708;}
.badge-L1 {background:#175cd3;}
.badge-NA {background:#475467;}
.answer-card {border:1px solid #d0d5dd;border-radius:10px;padding:14px 16px;margin:8px 0 16px 0;background:#fff;}
.quote {color:#344054;font-size:0.9rem;}
</style>
"""

EXAMPLES = [
    ("Q004", "布洛芬与华法林合用风险"),
    ("Q022", "克拉霉素孕妇能用吗"),
    ("Q028", "奥美拉唑与氯吡格雷"),
    ("Q041", "阿司匹林 + 布洛芬"),
    ("Q049", "说明书未提及的问题"),
    ("Q055", "个体化用药决策"),
]


@st.cache_data
def _load_golden() -> dict[str, dict]:
    data: dict[str, dict] = {}
    if GOLDEN_PATH.exists():
        with open(GOLDEN_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    data[item["id"]] = item
    return data


@st.cache_resource(show_spinner=False)
def _load_base_index(mode: str):
    return load_index(PROCESSED_DIR / f"index_{mode}", get_embedder())


def _disclaimer_html() -> str:
    return f"<div class='disclaimer-box'>{html.escape(DISCLAIMER)}</div>"


def _get_embedder_or_stop():
    try:
        return get_embedder()
    except Exception as exc:
        st.error("本地嵌入模型不可用。请检查模型下载/网络，或临时设置 ALLOW_HASH_FALLBACK=1 仅做界面调试。原始错误：" + repr(exc))
        st.stop()


def _process_upload(uploaded_file, embedder) -> dict:
    raw = uploaded_file.getvalue()
    file_hash = hashlib.sha256(raw).hexdigest()
    doc_id = "upload_" + file_hash[:8]
    upload_dir = CACHE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = upload_dir / f"{file_hash}.pdf"
    pdf_path.write_bytes(raw)
    parsed = parse_label(pdf_path)
    chunks = {mode: make_chunks(doc_id, parsed, mode) for mode in ("fixed", "section")}
    embeddings = {mode: embedder.encode([c["text"] for c in chunks[mode]]) for mode in chunks}
    name = f"上传：{uploaded_file.name}"
    register_uploaded_label(doc_id, name)
    return {
        "doc_id": doc_id,
        "name": name,
        "hash": file_hash,
        "page_count": parsed["page_count"],
        "sections": len(parsed["sections"]),
        "low_text": parsed["low_text"],
        "chunks": chunks,
        "embeddings": embeddings,
    }


def _build_selected_index(mode: str, selected_labels: list[str], upload: dict | None):
    base = _load_base_index(mode)
    selected = set(selected_labels)
    keep = [i for i, c in enumerate(base.chunks) if c.get("doc_id") in selected]
    chunks = [base.chunks[i] for i in keep]
    emb = [base.embeddings[i] for i in keep]
    if upload:
        chunks = chunks + upload["chunks"][mode]
        emb = emb + [upload["embeddings"][mode][i] for i in range(len(upload["chunks"][mode]))]
    if not chunks:
        return None
    return LocalIndex(chunks, np.vstack(emb), get_embedder())


def _save_feedback(qa_id: str, question: str, result: dict, vote: str) -> tuple[bool, str]:
    try:
        path = CACHE_DIR / "feedback.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "time": datetime.now().isoformat(timespec="seconds"),
                "answer_id": qa_id,
                "vote": vote,
                "question": question,
                "status": result.get("status"),
                "risk_level": result.get("risk_level"),
            }, ensure_ascii=False) + "\n")
        return True, ""
    except Exception as exc:
        return False, repr(exc)


def _record_feedback(qa_id: str, question: str, result: dict, vote: str) -> None:
    """Track the vote in this browser session and persist it for later analysis."""
    feedback = st.session_state.setdefault("feedback", {})
    previous = feedback.get(qa_id) or {}
    if previous.get("vote") == vote and previous.get("saved"):
        return
    saved, error = _save_feedback(qa_id, question, result, vote)
    feedback[qa_id] = {
        "vote": vote,
        "saved": saved,
        "error": error,
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    if saved:
        st.toast("感谢反馈，已记录为「有帮助」" if vote == "up" else "感谢反馈，已记录为「需改进」")


def render_result(question: str, result: dict, qa_id: str) -> None:
    status = result.get("status", "error")
    risk = normalize_level(result.get("risk_level", "NA"))
    if status == "error":
        badge = "系统异常（已安全降级）"
        badge_class = "NA"
    elif status == "not_mentioned":
        badge = "NA 未提及 / 无法判断"
        badge_class = "NA"
    elif status == "refuse":
        badge = "不提供个体化用药结论"
        badge_class = "NA"
    else:
        badge = LEVEL_NAMES.get(risk, risk)
        badge_class = risk
    st.markdown(
        f"<div class='answer-card'><div style='margin-bottom:8px;color:#475467'>问：{html.escape(question)}</div>"
        f"<span class='badge badge-{badge_class}'>{html.escape(badge)}</span>"
        f"<div style='margin-top:10px;white-space:pre-wrap'>{html.escape(result.get('answer_core', ''))}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    evidence = result.get("evidence", []) or []
    if evidence:
        with st.expander(f"原文依据（{len(evidence)} 条）", expanded=True):
            for i, ev in enumerate(evidence, start=1):
                level = normalize_level(ev.get("level", "NA"))
                st.markdown(
                    f"**[{i}] {html.escape(display_name(str(ev.get('doc_id'))))}｜PDF 第 {ev.get('page')} 页｜【{html.escape(str(ev.get('section')))}】**"
                    f"  <span class='badge badge-{level}'>{html.escape(LEVEL_NAMES.get(level, level))}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"<div class='quote'>“{html.escape(str(ev.get('quote', '')))}”</div>", unsafe_allow_html=True)
    context = result.get("context", []) or []
    if context:
        with st.expander("检索到的说明书片段（top-5）", expanded=False):
            for i, c in enumerate(context, start=1):
                st.markdown(
                    f"**[{i}] {html.escape(display_name(c.get('doc_id', '')))}｜第 {c.get('page')} 页｜【{html.escape(str(c.get('section', '未标注')))}】**"
                )
                st.caption(str(c.get("text", ""))[:420] + ("…" if len(str(c.get("text", ""))) > 420 else ""))
    st.caption(
        f"状态：{status} ｜ 风险分级：{risk} ｜ 耗时：{result.get('latency_ms', 0):.0f} ms ｜ "
        f"模型：{result.get('model', '')} ｜ 大模型调用：{result.get('llm_calls', 0)} 次"
    )
    c1, c2 = st.columns([1, 1])
    current_feedback = (st.session_state.get("feedback", {}) or {}).get(qa_id) or {}
    vote = current_feedback.get("vote")
    with c1:
        st.button(
            "👍 已反馈：有帮助" if vote == "up" else "👍 有帮助",
            key=f"fb_up_{qa_id}",
            on_click=_record_feedback,
            args=(qa_id, question, result, "up"),
            type="primary" if vote == "up" else "secondary",
            use_container_width=True,
        )
    with c2:
        st.button(
            "👎 已反馈：需改进" if vote == "down" else "👎 需改进",
            key=f"fb_down_{qa_id}",
            on_click=_record_feedback,
            args=(qa_id, question, result, "down"),
            type="primary" if vote == "down" else "secondary",
            use_container_width=True,
        )
    if vote:
        label = "有帮助" if vote == "up" else "需改进"
        if current_feedback.get("saved"):
            st.success(f"感谢你的反馈，已记录为「{label}」。")
        else:
            st.warning(
                "反馈已记录在当前会话中，但写入反馈文件失败："
                + str(current_feedback.get("error", "未知错误"))
            )
    else:
        st.caption("这个回答有帮助吗？点击上方按钮即可反馈。")
    st.markdown(_disclaimer_html(), unsafe_allow_html=True)
    st.divider()


def main() -> None:
    _load_cloud_secrets()
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("💊 药品说明书证据问答助手（科普版）")
    st.caption("只回答说明书原文怎么写、在第几页、属于哪类风险提示；不替代医生或药师的判断。")
    st.markdown(_disclaimer_html(), unsafe_allow_html=True)

    embedder = _get_embedder_or_stop()
    gold = _load_golden()
    labels = label_map()

    st.session_state.setdefault("selected_labels", ["ibuprofen_sr"])
    st.session_state.setdefault("uploads", {})
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("feedback", {})
    st.session_state.setdefault("question_input", "")

    def load_example(qid: str) -> None:
        item = gold.get(qid)
        if not item:
            return
        st.session_state["question_input"] = item["question"]
        st.session_state["selected_labels"] = [x for x in item["label_ids"] if x in labels]
        st.session_state["last_example"] = qid

    with st.sidebar:
        st.header("说明书选择")
        selected = st.multiselect(
            "选择 1–2 份预置说明书",
            options=list(labels.keys()),
            format_func=display_name,
            key="selected_labels",
            max_selections=2,
        )
        for doc_id in selected:
            item = labels[doc_id]
            st.caption(
                f"{item['generic_name']}｜{item.get('manufacturer', '')}｜版本/修订：{item.get('version_date', '')}"
            )
        st.divider()
        st.subheader("上传说明书 PDF")
        uploaded = st.file_uploader("文本型 PDF（不支持扫描件 OCR）", type=["pdf"], key="pdf_upload")
        upload = None
        if uploaded is not None:
            raw_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if raw_hash not in st.session_state["uploads"]:
                with st.spinner("正在解析并建立上传说明书的索引…"):
                    try:
                        st.session_state["uploads"][raw_hash] = _process_upload(uploaded, embedder)
                    except Exception as exc:
                        st.error(f"解析失败：{exc!r}")
            upload = st.session_state["uploads"].get(raw_hash)
            if upload:
                st.success(f"已解析：{upload['name']}（{upload['page_count']} 页，{upload['sections']} 个章节片段）")
                if upload.get("low_text"):
                    st.warning("该 PDF 文本量很少，可能为扫描件或排版特殊；建议换文本型 PDF。")
        st.divider()
        st.subheader("切分策略（实验对比）")
        mode_label = st.radio(
            "选择检索索引的切分方式",
            ["章节感知切分（推荐）", "固定长度切分（对比基线）"],
            index=0,
            label_visibility="collapsed",
        )
        mode = "section" if mode_label.startswith("章节") else "fixed"
        st.caption("章节感知保留【适应症】【禁忌】等结构并保持页码；固定长度为 400 字窗口、80 字重叠。")
        st.divider()
        st.subheader("风险分级图例")
        for level in ("L3", "L2", "L1", "NA"):
            st.markdown(f"<span class='badge badge-{level}'>{html.escape(LEVEL_NAMES[level])}</span>", unsafe_allow_html=True)
        st.caption("L3 明确禁忌/禁止联用；L2 慎用/需专业评估；L1 一般注意事项；NA 未提及/无法判断（不等于安全）。")
        st.divider()
        configured = LLMClient().is_configured()
        if configured:
            st.success("LLM API 已配置")
        else:
            st.warning("未检测到 LLM_API_KEY。请在项目根目录 .env 中配置后刷新。")

    st.subheader("示例问题")
    ex_cols = st.columns(3)
    for i, (qid, title) in enumerate(EXAMPLES):
        with ex_cols[i % 3]:
            st.button(title, key=f"example_{qid}", on_click=load_example, args=(qid,), use_container_width=True)

    with st.form("qa_form"):
        question = st.text_area(
            "请输入关于所选说明书的问题",
            key="question_input",
            height=100,
            placeholder="例如：布洛芬缓释胶囊与华法林同用有什么风险？",
        )
        submitted = st.form_submit_button("提交问题", type="primary")

    if submitted:
        q = (question or "").strip()
        if not q:
            st.warning("请先输入问题，或点选一个示例问题。")
        else:
            selected_docs = list(selected)
            if upload:
                selected_docs.append(upload["doc_id"])
            if not selected_docs:
                st.warning("请至少选择一份说明书，或上传一份 PDF。")
            elif not LLMClient().is_configured():
                st.error("未配置 LLM_API_KEY。请在项目根目录 .env 填写 Key 并刷新页面后重试。")
            else:
                try:
                    index = _build_selected_index(mode, selected, upload)
                    if index is None:
                        st.error("未找到可检索的说明书片段，请检查选择或上传文件。")
                    else:
                        with st.spinner("正在检索说明书并生成带证据的回答…"):
                            result = answer_question(q, selected_docs, index=index, config="P2", llm=LLMClient())
                        st.session_state["history"].insert(
                            0, {"id": uuid4().hex, "question": q, "result": result, "mode": mode}
                        )
                except Exception as exc:
                    st.error(f"生成失败：{exc!r}")

    history = st.session_state["history"]
    if history:
        st.subheader("回答记录")
        for idx, item in enumerate(history):
            qa_id = item.get("id")
            if not qa_id:
                qa_id = uuid4().hex
                item["id"] = qa_id
            st.caption(f"切分模式：{'章节感知' if item.get('mode') == 'section' else '固定长度'}")
            render_result(item["question"], item["result"], qa_id)
    else:
        st.info("选择说明书或上传 PDF，输入问题即可看到带原文页码与风险等级的回答。")


if __name__ == "__main__":
    main()
