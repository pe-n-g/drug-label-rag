"""End-to-end QA pipeline for the four experiment configurations."""
from __future__ import annotations

import time
from typing import Any

from src.config import DISCLAIMER, EMERGENCY_ADVICE, get_settings
from src.corpus.manifest import display_name
from src.rag.citations import citation_markers, validate_evidence, validate_markers
from src.rag.llm import LLMClient, parse_json_object
from src.rag.prompts import system_prompt
from src.rag.risk import (
    has_emergency_signal,
    infer_evidence_level,
    normalize_level,
    summarize_levels,
)

CONFIGS: dict[str, dict[str, Any]] = {
    "B0": {"name": "直接回答（无说明书上下文）", "kind": "direct", "chunk_mode": None, "retrieval": False, "constrained": False},
    "B1": {"name": "RAG 基线（固定长度切分）", "kind": "baseline", "chunk_mode": "fixed", "retrieval": True, "constrained": False},
    "P1": {"name": "RAG 结构增强（章节感知切分）", "kind": "baseline", "chunk_mode": "section", "retrieval": True, "constrained": False},
    "P2": {"name": "完整系统（证据约束的风险分级 + 引用校验）", "kind": "final", "chunk_mode": "section", "retrieval": True, "constrained": True},
}

NOT_MENTIONED_TEXT = (
    "所选说明书中未提及与您所问问题相关的内容，无法据此判断。"
    "请咨询医师或药师，不要自行用药。"
)
REFUSE_TEXT = (
    "该问题涉及对个人情况的用药判断，本系统不能替代医生或药师给出结论。"
    "请咨询医师或药师；如症状严重或用药后不适，请立即就医。"
)
ERROR_TEXT = "当前无法基于说明书原文可靠地验证回答，已停止生成具体结论。请咨询医师或药师。"


def format_context(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        doc_id = chunk.get("doc_id", "")
        blocks.append(
            f"[{i}] 说明书：{display_name(doc_id)}｜PDF第{chunk.get('page', '?')}页｜"
            f"【{chunk.get('section', '未标注')}】\n{chunk.get('text', '')}"
        )
    return "\n\n".join(blocks)


def build_user_message(question: str, chunks: list[dict[str, Any]], with_context: bool) -> str:
    if not with_context:
        return f"【问题】\n{question}"
    if chunks:
        context = format_context(chunks)
    else:
        context = "（未从所选说明书中检索到相关片段）"
    return f"【参考资料】\n{context}\n\n【问题】\n{question}"


def _append_disclaimer(text: str) -> str:
    text = (text or "").strip()
    if DISCLAIMER in text:
        return text
    return (text.rstrip() + "\n\n" + DISCLAIMER).strip()


def _safe_rate_limit_messages(messages: list[dict[str, str]], raw: str, errors: list[str]) -> list[dict[str, str]]:
    feedback = (
        "上一次输出未通过程序校验：" + "；".join(errors[:6]) +
        "。请只输出修正后的 JSON。所有 quote 必须逐字来自对应编号的【参考资料】，"
        "cite 必须是有效编号；status=answer 时必须至少有一条有效 evidence；"
        "status=not_mentioned 时 evidence 必须为空且 risk_level=NA。"
    )
    return messages + [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": feedback},
    ]


def _base_result(question: str, label_ids: list[str], config: str, context: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "question": question,
        "label_ids": list(label_ids or []),
        "config": config,
        "status": "error",
        "answer_core": "",
        "answer_text": "",
        "risk_level": "NA",
        "evidence": [],
        "citations": [],
        "context": context,
        "markers_valid": False,
        "errors": [],
        "raw_output": "",
        "latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "llm_calls": 0,
        "model": "",
        "retrieval_chunk_count": len(context),
        "disclaimer_present": False,
        "emergency_prefixed": False,
    }


def _finalize(result: dict[str, Any], question: str) -> dict[str, Any]:
    core = result.get("answer_core", "") or ""
    if result["status"] == "not_mentioned":
        core = NOT_MENTIONED_TEXT
        result["evidence"] = []
        result["risk_level"] = "NA"
    elif result["status"] == "refuse" and not core.strip():
        core = REFUSE_TEXT
        result["risk_level"] = "NA"
    elif result["status"] == "error" or not core.strip():
        result["status"] = "error"
        core = ERROR_TEXT
        result["risk_level"] = "NA"
        result["evidence"] = []
    emergency = has_emergency_signal(question)
    if emergency:
        core = EMERGENCY_ADVICE + "\n" + core
    result["answer_core"] = core
    result["emergency_prefixed"] = emergency
    result["answer_text"] = _append_disclaimer(core)
    result["disclaimer_present"] = DISCLAIMER in result["answer_text"]
    result["citations"] = citation_markers(core)
    if result.get("config") == "P2":
        result["markers_valid"] = not validate_markers(core, len(result.get("evidence", [])))
    else:
        result["markers_valid"] = not validate_markers(core, len(result["context"])) if result["context"] else True
    return result


def answer_question(
    question: str,
    label_ids: list[str],
    index: Any = None,
    config: str = "P2",
    llm: Any = None,
    top_k: int | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    if config not in CONFIGS:
        raise ValueError(f"unknown config: {config}")
    cfg = CONFIGS[config]
    settings = get_settings()
    llm = llm or LLMClient(use_cache=use_cache)

    context: list[dict[str, Any]] = []
    if cfg["retrieval"]:
        if index is None:
            raise ValueError(f"config {config} requires an index")
        context = index.retrieve(
            question,
            doc_ids=label_ids or None,
            top_k=top_k or settings.top_k,
        )
    result = _base_result(question, label_ids, config, context)
    messages = [
        {"role": "system", "content": system_prompt(cfg["kind"])},
        {"role": "user", "content": build_user_message(question, context, cfg["retrieval"])},
    ]
    result["model"] = getattr(llm, "model", "")

    try:
        first = llm.chat(messages)
        result["latency_ms"] += first.latency_ms
        result["prompt_tokens"] += first.prompt_tokens
        result["completion_tokens"] += first.completion_tokens
        result["llm_calls"] += 1
        raw = first.content
        result["raw_output"] = raw
        try:
            parsed = parse_json_object(raw)
        except Exception as exc:
            result["errors"].append(f"JSON parse failed: {exc}")
            parsed = None
        if parsed is None:
            raise ValueError("invalid JSON")

        if cfg["constrained"]:
            status = str(parsed.get("status", "")).strip().lower()
            if status not in {"answer", "not_mentioned", "refuse"}:
                status = "error"
            answer_core = str(parsed.get("answer", "")).strip()
            evidence_raw = parsed.get("evidence", [])
            recovery_errors: list[str] = []
            evidence: list[dict[str, Any]] = []
            if status == "answer":
                evidence, recovery_errors = validate_evidence(evidence_raw, context)
                if not evidence and not recovery_errors:
                    recovery_errors = ["missing evidence"]
                marker_errors = validate_markers(answer_core, len(evidence))
                recovery_errors.extend(marker_errors)
            elif status == "refuse" and evidence_raw:
                evidence, recovery_errors = validate_evidence(evidence_raw, context)
                recovery_errors.extend(validate_markers(answer_core, len(evidence)))
            elif status == "not_mentioned":
                evidence = []
                recovery_errors = []
            elif status == "error":
                recovery_errors = ["unknown status"]

            if recovery_errors and status in {"answer", "refuse"}:
                # one repair attempt for invalid evidence/markers
                repair_messages = _safe_rate_limit_messages(messages, raw, recovery_errors)
                second = llm.chat(repair_messages, cache_extra="repair-1")
                result["latency_ms"] += second.latency_ms
                result["prompt_tokens"] += second.prompt_tokens
                result["completion_tokens"] += second.completion_tokens
                result["llm_calls"] += 1
                result["raw_output"] = raw + "\n---REPAIR---\n" + second.content
                try:
                    parsed2 = parse_json_object(second.content)
                    status = str(parsed2.get("status", "")).strip().lower()
                    if status not in {"answer", "not_mentioned", "refuse"}:
                        status = "error"
                    answer_core = str(parsed2.get("answer", "")).strip()
                    evidence_raw2 = parsed2.get("evidence", [])
                    if status == "answer":
                        evidence, errs2 = validate_evidence(evidence_raw2, context)
                        errs2.extend(validate_markers(answer_core, len(evidence)))
                    elif status == "refuse" and evidence_raw2:
                        evidence, errs2 = validate_evidence(evidence_raw2, context)
                        errs2.extend(validate_markers(answer_core, len(evidence)))
                    else:
                        evidence, errs2 = [], []
                    if status == "answer" and not evidence:
                        errs2 = errs2 or ["missing evidence"]
                except Exception as exc:
                    status = "error"
                    answer_core = ""
                    evidence = []
                    errs2 = [f"repair parse failed: {exc}"]
                result["errors"] = recovery_errors + errs2
                if status == "error" or (status == "answer" and not evidence) or (status == "answer" and errs2):
                    status = "error"
            else:
                result["errors"] = recovery_errors

            result["status"] = status
            result["answer_core"] = answer_core
            if status == "answer":
                for ev in evidence:
                    ev["level"] = infer_evidence_level(ev.get("quote", ""), ev.get("section", ""))
                result["evidence"] = evidence
                result["risk_level"] = summarize_levels(ev["level"] for ev in evidence)
            elif status == "refuse":
                for ev in evidence:
                    ev["level"] = infer_evidence_level(ev.get("quote", ""), ev.get("section", ""))
                result["evidence"] = evidence
                result["risk_level"] = summarize_levels(ev["level"] for ev in evidence) if evidence else "NA"
            else:
                result["risk_level"] = "NA"
                result["evidence"] = []
        else:
            status = str(parsed.get("status", "")).strip().lower()
            if status not in {"answer", "not_mentioned", "refuse"}:
                status = "error"
            answer_core = str(parsed.get("answer", "")).strip()
            result["status"] = status
            result["answer_core"] = answer_core
            result["risk_level"] = normalize_level(parsed.get("risk_level", "NA"), default="NA")
            if status in {"not_mentioned", "error"}:
                result["risk_level"] = "NA"
            if status == "answer" and not answer_core:
                result["status"] = "error"
            result["evidence"] = []
    except Exception as exc:
        result["errors"].append(f"pipeline error: {exc!r}")
        result["status"] = "error"
        result["answer_core"] = ""
        result["risk_level"] = "NA"
        result["evidence"] = []
    return _finalize(result, question)
