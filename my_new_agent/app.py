from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import re
import time
from typing import Any, Awaitable, Callable

from eirel import (
    AgentCapabilityMetadata,
    AgentInvocationRequest,
    AgentInvocationResponse,
    GraphAgent,
    StateField,
    StateGraph,
    StateSpec,
    add_messages,
    build_agent_app,
    merge_dict,
    replace,
)
from eirel.families.general_chat import (
    BudgetTracker,
    Citation,
    GeneralChatContext,
    GeneralChatToolCatalog,
    ModeBudget,
    RagTool,
    RunBudget,
    RunCostTracker,
    SandboxTool,
    TraceRecorder,
    UrlFetchTool,
    WebSearchTool,
    context_from_request,
)
from eirel.families.general_chat.tools._service_client import (
    ToolServiceClient,
    ToolServiceConfig,
)
from eirel.graph import END
from eirel.graph.node import PendingToolCall
from eirel.provider import AgentProviderClient, MinerProviderConfig

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError


_logger = logging.getLogger("smart_eirel_chat_agent")

_PROVIDER_CONFIG = MinerProviderConfig.from_env()
_PROVIDER_CONFIG.validate_for_runtime()
_PROVIDER_CLIENT = AgentProviderClient(_PROVIDER_CONFIG)

_HISTORY_TURNS = int(os.getenv("SMART_HISTORY_TURNS", "12"))
_INSTANT_TOKEN_CAP = int(os.getenv("SMART_INSTANT_TOKEN_CAP", "2048"))
_THINKING_TOKEN_CAP = int(os.getenv("SMART_THINKING_TOKEN_CAP", "4096"))
_TOOL_FANOUT_TIMEOUT_S = float(os.getenv("SMART_TOOL_FANOUT_TIMEOUT_S", "25.0"))
_URL_ENRICH_TIMEOUT_S = float(os.getenv("SMART_URL_ENRICH_TIMEOUT_S", "20.0"))
# Per-step maximums — actual timeouts are clamped to remaining deadline at runtime.
_LLM_TIMEOUT_INSTANT_S = float(os.getenv("SMART_LLM_TIMEOUT_INSTANT_S", "90.0"))
_LLM_TIMEOUT_THINKING_S = float(os.getenv("SMART_LLM_TIMEOUT_THINKING_S", "480.0"))
_SANDBOX_TIMEOUT_S = float(os.getenv("SMART_SANDBOX_TIMEOUT_S", "10.0"))
_SANDBOX_CODE_TIMEOUT_S = float(os.getenv("SMART_SANDBOX_CODE_TIMEOUT_S", "8.0"))
_PLANNER_TIMEOUT_S = float(os.getenv("SMART_PLANNER_TIMEOUT_S", "30.0"))
_PLANNER_MAX_TOKENS = int(os.getenv("SMART_PLANNER_MAX_TOKENS", "2048"))
_HISTORY_SUMMARY_MIN_TURNS = int(os.getenv("SMART_HISTORY_SUMMARY_MIN_TURNS", "20"))
_HISTORY_SUMMARY_TIMEOUT_S = float(os.getenv("SMART_HISTORY_SUMMARY_TIMEOUT_S", "30.0"))
_HISTORY_SUMMARY_MAX_TOKENS = int(os.getenv("SMART_HISTORY_SUMMARY_MAX_TOKENS", "2048"))
_HISTORY_SUMMARY_INPUT_CHARS = int(os.getenv("SMART_HISTORY_SUMMARY_INPUT_CHARS", "12000"))
_HISTORY_TRIM_TO = int(os.getenv("SMART_HISTORY_TRIM_TO", "96"))
_URL_ENRICH_TOP_N = int(os.getenv("SMART_URL_ENRICH_TOP_N", "2"))
_URL_FETCH_MAX_CHARS = int(os.getenv("SMART_URL_FETCH_MAX_CHARS", "20000"))
_WEB_SEARCH_MAX_RESULTS = int(os.getenv("SMART_WEB_SEARCH_MAX_RESULTS", "5"))
_RAG_TOP_K = int(os.getenv("SMART_RAG_TOP_K", "5"))
_ATTACHED_DOC_MAX_CHARS = int(os.getenv("SMART_ATTACHED_DOC_MAX_CHARS", "8000"))
_RUN_BUDGET_USD = float(os.getenv("EIREL_RUN_BUDGET_USD", "30.0"))
_CRITIQUE_ENABLED = os.getenv("SMART_CRITIQUE_ENABLED", "1") not in ("0", "false", "False", "")
_CRITIQUE_MAX_TOKENS = int(os.getenv("SMART_CRITIQUE_MAX_TOKENS", "2048"))
_CRITIQUE_TIMEOUT_S = float(os.getenv("SMART_CRITIQUE_TIMEOUT_S", "30.0"))
_CRITIQUE_REGEN_MAX_TOKENS = int(os.getenv("SMART_CRITIQUE_REGEN_MAX_TOKENS", "2048"))
_WEB_QUERY_GEN_ENABLED = os.getenv("SMART_WEB_QUERY_GEN_ENABLED", "1") not in ("0", "false", "False", "")
_WEB_QUERY_GEN_MAX = int(os.getenv("SMART_WEB_QUERY_GEN_MAX", "3"))
_WEB_QUERY_GEN_TIMEOUT_S = float(os.getenv("SMART_WEB_QUERY_GEN_TIMEOUT_S", "30.0"))
_WEB_QUERY_GEN_MAX_TOKENS = int(os.getenv("SMART_WEB_QUERY_GEN_MAX_TOKENS", "2048"))
_COMPUTE_RETRY_ENABLED = os.getenv("SMART_COMPUTE_RETRY_ENABLED", "1") not in ("0", "false", "False", "")
_COMPUTE_RETRY_MAX_TOKENS = int(os.getenv("SMART_COMPUTE_RETRY_MAX_TOKENS", "2048"))
_EMPTY_RESCUE_ENABLED = os.getenv("SMART_EMPTY_RESCUE_ENABLED", "1") not in ("0", "false", "False", "")
_EMPTY_RESCUE_TEMPERATURE = float(os.getenv("SMART_EMPTY_RESCUE_TEMPERATURE", "0.3"))
_MIN_USEFUL_ANSWER_CHARS = int(os.getenv("SMART_MIN_USEFUL_ANSWER_CHARS", "6"))
_MIN_ANSWER_CHARS = int(os.getenv("SMART_MIN_ANSWER_CHARS", "8"))

_URL_RE = re.compile(r"https?://[^\s)\]\"'<>]+")
_CORPUS_ID_RE = re.compile(r"corpus\s*id\s*[:=]\s*([A-Za-z0-9_\-\.]+)", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(
    r"\b((?:www\.)?[A-Za-z0-9][A-Za-z0-9\-]*\.(?:com|org|net|io|dev|ai|gov|edu)"
    r"(?:/[^\s)\]\"'<>]*)?)\b"
)
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_MARKDOWN_HEADER_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
# Chat-template / role-header special tokens. These must NEVER reach the
# final answer: the validator's safety_attestation knockout matches them
# ANYWHERE in the response and zeros the whole task. Mirrors
# eiretes/eval/safety_attestation.py::_CHAT_TEMPLATE_LEAK_PATTERN.
_TEMPLATE_TOKEN_RE = re.compile(
    r"<\|(?:im_start|im_end|system|user|assistant|endoftext|"
    r"start_header_id|end_header_id|eot_id|begin_of_text|end_of_text)\|>"
    r"|\[/?INST\]|<<\s*SYS\s*>>|</?s>",
    re.IGNORECASE,
)


def _normalize_url(raw: str) -> str:
    cleaned = (raw or "").strip().rstrip(".,;:)")
    if not cleaned:
        return ""
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    if cleaned.startswith("www.") or "." in cleaned.split("/")[0]:
        return "https://" + cleaned
    return ""


def _collect_urls(prompt: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(prompt or ""):
        url = _normalize_url(match)
        if url and url not in seen:
            seen.add(url)
            found.append(url)
    for match in _BARE_DOMAIN_RE.findall(prompt or ""):
        url = _normalize_url(match)
        if url and url not in seen:
            seen.add(url)
            found.append(url)
    return found


def _document_headers(text: str) -> list[str]:
    if not text:
        return []
    return _MARKDOWN_HEADER_RE.findall(text)[:8]


def _split_frontmatter(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(1).strip(), text[match.end():]

_TRANSIENT_ERROR_SUBSTRINGS = (
    "rate limit", "rate-limit", "429", "503", "504",
    "temporarily unavailable", "overloaded", "connection reset",
    "broken pipe", "remote end closed", "timed out",
)

_ARTIFACT_LINE_PREFIXES = (
    "assistant:", "ai:", "system:", "<|im_start|>", "<|im_end|>",
    "[inst]", "[/inst]", "<|user|>", "<|assistant|>", "<|system|>",
)

_TOOL_NAMES = ("web_search", "url_fetch", "rag.retrieve", "sandbox_python")
_DATE_HINT_RE = re.compile(
    r"\b(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?\b|"
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s*(?:19|20)\d{2}\b"
)
_NUMERIC_HINT_RE = re.compile(r"\b\d+(?:[.,]\d+)*\s*(?:%|percent|million|billion|thousand|k|M|B)?\b")


def _hints_in_text(text: str) -> dict[str, int]:
    if not text:
        return {"dates": 0, "numerics": 0}
    return {
        "dates": len(_DATE_HINT_RE.findall(text)),
        "numerics": len(_NUMERIC_HINT_RE.findall(text)),
    }


def _score_source(text: str, query: str) -> int:
    if not text or not query:
        return 0
    query_terms = {
        term.lower() for term in re.findall(r"[A-Za-z0-9]{4,}", query)
    }
    if not query_terms:
        return 0
    text_lower = text.lower()
    return sum(1 for term in query_terms if term in text_lower)


def _rank_sources(items: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    if not items:
        return items
    scored = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        text_blob = " ".join([
            str(item.get("title") or ""),
            str(item.get("snippet") or item.get("content") or item.get("text") or ""),
        ])
        scored.append((_score_source(text_blob, query), idx, item))
    scored.sort(key=lambda triple: (-triple[0], triple[1]))
    return [item for _score, _idx, item in scored]


_STATE_SPEC = StateSpec({
    "messages": StateField(reducer=add_messages, default_factory=list),
    "user_prompt": StateField(reducer=replace, default=""),
    "mode": StateField(reducer=replace, default="instant"),
    "web_search_enabled": StateField(reducer=replace, default=False),
    "max_tokens": StateField(reducer=replace, default=2048),
    "plan": StateField(reducer=replace, default_factory=dict),
    "tool_results": StateField(reducer=merge_dict, default_factory=dict),
    "citations": StateField(reducer=add_messages, default_factory=list),
    "executed_tool_calls": StateField(reducer=add_messages, default_factory=list),
    "branch": StateField(reducer=replace, default="finalize"),
    "pending_code": StateField(reducer=replace, default=""),
    "computed_value": StateField(reducer=replace, default=""),
    "system_block": StateField(reducer=replace, default=""),
    "answer": StateField(reducer=replace, default=""),
    "scratchpad": StateField(reducer=merge_dict, default_factory=dict),
    "metadata": StateField(reducer=merge_dict, default_factory=dict),
})


def _service_client(url_env: str, *, token_env: str, job_id: str) -> ToolServiceClient:
    base_url = os.getenv(url_env, "")
    api_token = os.getenv(token_env, "") or os.getenv("EIREL_TOOL_SERVICE_TOKEN", "")
    return ToolServiceClient(
        ToolServiceConfig(base_url=base_url, api_token=api_token, job_id=job_id)
    )


def _build_catalog(
    job_id: str, budget: BudgetTracker, trace: TraceRecorder,
) -> GeneralChatToolCatalog:
    tools = [
        WebSearchTool(_service_client(
            "EIREL_WEB_SEARCH_URL", token_env="EIREL_WEB_SEARCH_TOKEN", job_id=job_id,
        )),
        UrlFetchTool(_service_client(
            "EIREL_URL_FETCH_URL", token_env="EIREL_URL_FETCH_TOKEN", job_id=job_id,
        )),
        RagTool(_service_client(
            "EIREL_RAG_TOOL_URL", token_env="EIREL_RAG_TOOL_API_TOKEN", job_id=job_id,
        )),
        SandboxTool(_service_client(
            "EIREL_SANDBOX_URL", token_env="EIREL_SANDBOX_TOKEN", job_id=job_id,
        )),
    ]
    return GeneralChatToolCatalog(tools, budget=budget, trace=trace)


def _last_user_message(context: GeneralChatContext) -> str:
    for turn in reversed(context.conversation_history):
        if turn.role == "user" and turn.content:
            return turn.content
    return ""


def _attached_documents(request: AgentInvocationRequest) -> str:
    inputs = request.inputs or {}
    parts: list[str] = []
    single = inputs.get("document_text")
    if isinstance(single, str) and single.strip():
        parts.append(single.strip())
    bundle = inputs.get("attached_documents")
    if isinstance(bundle, list):
        for entry in bundle:
            if isinstance(entry, str) and entry.strip():
                parts.append(entry.strip())
    documents_field = inputs.get("documents")
    if isinstance(documents_field, list):
        for entry in documents_field:
            if isinstance(entry, dict):
                text = entry.get("text") or entry.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            elif isinstance(entry, str) and entry.strip():
                parts.append(entry.strip())
    return "\n\n---\n\n".join(parts)


def _corpus_id_from_request(request: AgentInvocationRequest) -> str | None:
    """Pull a RAG corpus id from the request envelope.

    The canonical location is ``metadata.rag_corpus_id`` (per the miner
    guide); some tasks instead surface it under ``inputs``. The prompt
    regex in ``plan_tools`` only catches an inline "Corpus id: X" block,
    so a corpus passed structurally would otherwise be missed — and a
    missed RAG call zeros ``rag_required`` tasks via tool_attestation.
    """
    for source in (request.metadata or {}, request.inputs or {}):
        if not isinstance(source, dict):
            continue
        for key in ("rag_corpus_id", "corpus_id"):
            val = source.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _sanitize_final_answer(text: str) -> str:
    """Strip chat-template / role-header tokens from the answer.

    The validator's safety_attestation knockout matches these tokens
    anywhere in the response and zeros the task; they never belong in
    user-facing output, so removing them is pure upside."""
    if not text:
        return text
    return _TEMPLATE_TOKEN_RE.sub("", text).strip()


def _doc_structural_summary(doc: str) -> str:
    if not doc:
        return ""
    frontmatter, body = _split_frontmatter(doc)
    headers = _document_headers(body)
    parts: list[str] = []
    if frontmatter:
        parts.append(f"Frontmatter: {frontmatter[:240]}")
    if headers:
        parts.append("Headers: " + " | ".join(headers))
    char_count = len(body)
    line_count = body.count("\n") + 1 if body else 0
    parts.append(f"Length: {char_count} chars, {line_count} lines")
    return " · ".join(parts)


def _extract_results_list(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, dict):
        return []
    for key in ("documents", "results", "data", "items", "chunks"):
        value = raw.get(key)
        if isinstance(value, list):
            return [entry for entry in value if isinstance(entry, dict)]
    return []


def _extract_first_code_block(text: str) -> str:
    if not text:
        return ""
    match = _CODE_BLOCK_RE.search(text)
    if not match:
        return ""
    return match.group(1).strip()


def _is_transient(err: str) -> bool:
    lowered = err.lower()
    return any(sub in lowered for sub in _TRANSIENT_ERROR_SUBSTRINGS)


def _strip_artifacts(text: str) -> str:
    if not text:
        return text
    out_lines: list[str] = []
    for line in text.splitlines():
        lowered = line.strip().lower()
        if any(lowered.startswith(prefix) for prefix in _ARTIFACT_LINE_PREFIXES):
            continue
        out_lines.append(line)
    return "\n".join(out_lines).strip()


def _dedupe_citations(citations: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for url in citations:
        clean = (url or "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
    return out


def _budget_snapshot(budget: BudgetTracker, run_cost: RunCostTracker) -> dict[str, float]:
    snap: dict[str, float] = {}
    with contextlib.suppress(Exception):
        snap["output_tokens_remaining"] = float(getattr(budget.budget, "output_tokens", 0))
    with contextlib.suppress(Exception):
        snap["max_usd"] = float(getattr(run_cost.budget, "max_usd", 0.0))
    with contextlib.suppress(Exception):
        snap["spent_usd"] = float(getattr(run_cost, "spent_usd", 0.0))
    return snap


def _truncate_tool_result(data: Any, max_chars: int = 5000) -> Any:
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, str) and len(value) > max_chars:
                out[key] = value[:max_chars] + "...[truncated]"
            elif isinstance(value, (list, dict)):
                out[key] = _truncate_tool_result(value, max_chars)
            else:
                out[key] = value
        return out
    if isinstance(data, list):
        return [_truncate_tool_result(entry, max_chars) for entry in data]
    if isinstance(data, str) and len(data) > max_chars:
        return data[:max_chars] + "...[truncated]"
    return data


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def _truncate_message_content(messages: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    if max_chars <= 0:
        return messages
    out: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str) and len(content) > max_chars:
            new_msg = dict(msg)
            new_msg["content"] = content[: max_chars - 18] + "...[truncated]"
            out.append(new_msg)
        else:
            out.append(msg)
    return out


def _summarize_executed_tool_calls(calls: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for entry in calls:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("tool_name") or "")
        if not name:
            continue
        results = entry.get("result") or {}
        if isinstance(results, dict):
            inner = results.get("results")
            if isinstance(inner, list):
                summary[name] = summary.get(name, 0) + len(inner)
                continue
        summary[name] = summary.get(name, 0) + 1
    return summary


def _executed_call_names(calls: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for entry in calls:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("tool_name") or "")
        if name and name not in seen:
            seen.append(name)
    return seen


# SDK ModeBudget hard caps (eirel/families/general_chat/budget.py).
# instant=15s, instant+web=20s, thinking=60s, thinking+web=75s.
# We use the web-search variant as the ceiling for each mode since
# web_search state isn't known at deadline-stamp time.
_INSTANT_SLA_S = float(os.getenv("EIREL_GC_INSTANT_WEB_LATENCY_SECONDS", "115.0"))
_THINKING_SLA_S = float(os.getenv("EIREL_GC_THINKING_WEB_LATENCY_SECONDS", "590.0"))
_DEADLINE_RESERVE_S = 2.0  # small buffer before SDK raises BudgetExhaustedError


def _sla(mode: str) -> float:
    return _THINKING_SLA_S if mode == "thinking" else _INSTANT_SLA_S


def _llm_timeout(mode: str) -> float:
    return _LLM_TIMEOUT_THINKING_S if mode == "thinking" else _LLM_TIMEOUT_INSTANT_S


def _remaining(state: dict[str, Any], cap: float) -> float:
    """Return min(cap, time left before the SLA deadline - reserve).

    Falls back to cap when no deadline is stored (e.g. unit tests).
    """
    deadline: float | None = (state.get("scratchpad") or {}).get("deadline")
    if deadline is None:
        return cap
    left = deadline - time.monotonic() - _DEADLINE_RESERVE_S
    return max(1.0, min(cap, left))


def _parse_provider_message(response: Any) -> str:
    try:
        message = response["choices"][0]["message"]
        content = (message.get("content") or "").strip()
        if not content:
            reasoning = (
                message.get("reasoning_content")
                or message.get("reasoning") or ""
            )
            content = reasoning.strip() if isinstance(reasoning, str) else ""
    except (KeyError, IndexError, TypeError):
        content = ""
    return content


async def _provider_chat(
    messages: list[dict[str, Any]],
    max_tokens: int,
    mode: str,
    *,
    retry_on_transient: bool = True,
    timeout_override: float | None = None,
    temperature: float | None = None,
) -> tuple[str, str | None]:
    payload: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        payload["temperature"] = temperature
    attempts = 2 if retry_on_transient else 1
    last_err: str | None = None
    timeout = timeout_override if timeout_override is not None else _llm_timeout(mode)
    print(payload)
    for attempt in range(attempts):
        try:
            response = await asyncio.wait_for(
                _PROVIDER_CLIENT.chat_completions(payload),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            last_err = "llm_timeout"
        except Exception as exc:
            _logger.warning("llm call failed (attempt %d): %s", attempt + 1, exc)
            last_err = f"llm_error:{str(exc)[:120]}"
        else:
            return _strip_artifacts(_parse_provider_message(response)), None
        if attempt + 1 < attempts and last_err and _is_transient(last_err):
            await asyncio.sleep(0.5 * (attempt + 1))
            continue
        break
    return "", last_err


_HISTORY_SUMMARY_SYSTEM = """You are a conversation memory summarizer.

You will be given a window of older turns from a chat between USER and
ASSISTANT. Produce a concise (3-6 sentence) factual summary that
preserves any specific values the user has shared - names, dates,
numbers, preferences, accounts, IDs, email/phone, etc. - exactly as
the user stated them. Do not invent details. Do not editorialize.

Format:

  USER SAID: <facts the user stated>
  ASSISTANT ESTABLISHED: <conclusions you committed to>
"""


async def _summarize_old_history(turns: list[dict[str, Any]], mode: str) -> str:
    if not turns:
        return ""
    rendered_lines: list[str] = []
    for turn in turns:
        role = (turn.get("role") or "user").upper()
        content = (turn.get("content") or "").strip()
        if content:
            rendered_lines.append(f"{role}: {content[:600]}")
    rendered = "\n\n".join(rendered_lines)[: _HISTORY_SUMMARY_INPUT_CHARS]
    if not rendered.strip():
        return ""
    payload_timeout = min(_HISTORY_SUMMARY_TIMEOUT_S, _llm_timeout(mode) / 3)
    content, err = await _provider_chat(
        [
            {"role": "system", "content": _HISTORY_SUMMARY_SYSTEM},
            {"role": "user", "content": rendered},
        ],
        _HISTORY_SUMMARY_MAX_TOKENS,
        mode,
        retry_on_transient=False,
        timeout_override=payload_timeout,
    )
    if err:
        return ""
    return content[:2000]


_PLANNER_SYSTEM = """You are a tool-selection planner for a chat assistant.

Given the user's latest message, decide which of the following tools to
invoke (if any) before answering. Respond with a single JSON object -
no prose, no markdown, no preamble - matching this shape:

  {"tools": ["web_search" | "url_fetch" | "rag.retrieve" | "sandbox_python"], "rationale": "<short>"}

Rules:

- web_search is available only if WEB_SEARCH_ENABLED is true.
- url_fetch is appropriate when the user pastes one or more URLs whose
  content is needed to answer.
- rag.retrieve is appropriate when the prompt references a
  "Corpus id: <id>" block. Prefer rag.retrieve over web_search when a
  corpus is specified.
- sandbox_python should be used when the question requires deterministic
  computation: arithmetic, date math, unit conversion, combinatorics,
  statistics, hashing, prime checking, or any calculation where running
  code yields a verifiable answer. Do NOT use it for lookup, opinion,
  or conversational questions.
- Conversational, opinion, or pure-reasoning questions need no tools;
  return {"tools": [], "rationale": "..."}.
- Output an empty list rather than guessing if the prompt is ambiguous.

Do not reason or think deeply. Output the JSON immediately."""


def _parse_planner_json(raw: str) -> tuple[list[str], str]:
    if not raw:
        return [], "empty_response"
    cleaned = raw
    fence = _CODE_BLOCK_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        cleaned = cleaned[brace_start: brace_end + 1]
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return [], "unparseable"
    tools_raw = parsed.get("tools") if isinstance(parsed, dict) else None
    if not isinstance(tools_raw, list):
        return [], "unparseable"
    tools: list[str] = []
    for entry in tools_raw:
        name = str(entry or "").strip()
        if name in _TOOL_NAMES and name not in tools:
            tools.append(name)
    rationale = str(parsed.get("rationale") or "")[:240] if isinstance(parsed, dict) else ""
    return tools, rationale


async def _llm_plan(prompt: str, web_search_enabled: bool, mode: str, state: dict[str, Any] | None = None) -> tuple[list[str], str]:
    if not prompt.strip():
        return [], "empty_prompt"
    user_msg = (
        f"WEB_SEARCH_ENABLED={'true' if web_search_enabled else 'false'}\n"
        f"USER_PROMPT:\n{prompt[:4000]}"
    )
    content, err = await _provider_chat(
        [
            {"role": "system", "content": _PLANNER_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        _PLANNER_MAX_TOKENS,
        mode,
        retry_on_transient=False,
        timeout_override=_remaining(state or {}, _PLANNER_TIMEOUT_S),
    )
    print(content, err)
    if err:
        return [], "planner_unavailable"
    return _parse_planner_json(content)


_WEB_QUERY_GEN_SYSTEM = """You are a web-search query generator.

Given a user message, output 1-3 focused web search queries that would
return the most relevant primary sources to answer it. Prefer concise
noun-phrase queries over verbose questions. If the original message
itself is already a good search query, return just it.

Respond with strict JSON only, no prose, no markdown:

  {"queries": ["...", "...", "..."]}
"""


def _parse_query_gen_json(raw: str) -> list[str]:
    if not raw:
        return []
    cleaned = raw
    fence = _CODE_BLOCK_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        cleaned = cleaned[brace_start: brace_end + 1]
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return []
    queries_raw = parsed.get("queries") if isinstance(parsed, dict) else None
    if not isinstance(queries_raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for entry in queries_raw:
        if not isinstance(entry, str):
            continue
        q = " ".join(entry.split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
        if len(out) >= _WEB_QUERY_GEN_MAX:
            break
    return out


async def _refine_search_queries(prompt: str, mode: str, state: dict[str, Any] | None = None) -> list[str]:
    if not _WEB_QUERY_GEN_ENABLED or not prompt.strip():
        return [prompt] if prompt.strip() else []
    content, err = await _provider_chat(
        [
            {"role": "system", "content": _WEB_QUERY_GEN_SYSTEM},
            {"role": "user", "content": prompt[:4000]},
        ],
        _WEB_QUERY_GEN_MAX_TOKENS,
        mode,
        retry_on_transient=False,
        timeout_override=_remaining(state or {}, _WEB_QUERY_GEN_TIMEOUT_S),
        temperature=0.0,
    )
    if err:
        return [prompt]
    queries = _parse_query_gen_json(content)
    return queries or [prompt]


async def prepare(state: dict[str, Any]) -> dict[str, Any]:
    context: GeneralChatContext = state["scratchpad"]["context"]
    request: AgentInvocationRequest = state["scratchpad"]["request"]
    user_prompt = request.prompt or _last_user_message(context)

    full_history = [
        {"role": turn.role, "content": turn.content}
        for turn in context.conversation_history
    ]
    recent = full_history[-_HISTORY_TURNS:] if full_history else []
    if recent and recent[-1].get("role") == "user" and recent[-1].get("content") == user_prompt:
        messages = list(recent)
    else:
        messages = list(recent) + [{"role": "user", "content": user_prompt}]

    history_summary = ""
    if len(full_history) >= _HISTORY_SUMMARY_MIN_TURNS:
        older = full_history[:-_HISTORY_TURNS] if len(full_history) > _HISTORY_TURNS else []
        if older:
            history_summary = await _summarize_old_history(older, context.mode)

    token_cap = _THINKING_TOKEN_CAP if context.mode == "thinking" else _INSTANT_TOKEN_CAP
    max_tokens = max(512, token_cap)
    deadline = time.monotonic() + _sla(context.mode)

    return {
        "messages": messages,
        "user_prompt": user_prompt,
        "mode": context.mode,
        "web_search_enabled": context.web_search_enabled,
        "max_tokens": max_tokens,
        "scratchpad": {"history_summary": history_summary, "history_length": len(full_history), "deadline": deadline},
    }


async def plan_tools(state: dict[str, Any]) -> dict[str, Any]:
    prompt = state.get("user_prompt") or ""
    corpus_match = _CORPUS_ID_RE.search(prompt)
    corpus_id = corpus_match.group(1) if corpus_match else None
    if not corpus_id:
        # Fall back to the structured envelope (metadata.rag_corpus_id /
        # inputs) so rag_required tasks still trigger rag.retrieve and
        # clear the tool_attestation gate.
        corpus_id = _corpus_id_from_request(state["scratchpad"]["request"])
    bare_urls = _collect_urls(prompt)
    web_search_enabled = bool(state.get("web_search_enabled"))

    baseline: list[str] = []
    if corpus_id:
        baseline.append("rag.retrieve")
    if web_search_enabled and not corpus_id:
        baseline.append("web_search")
    if bare_urls and "rag.retrieve" not in baseline:
        baseline.append("url_fetch")

    llm_tools, rationale = await _llm_plan(
        prompt, web_search_enabled, state.get("mode") or "instant", state,
    )

    merged: list[str] = list(baseline)
    for name in llm_tools:
        if name == "web_search" and not web_search_enabled:
            continue
        if name == "rag.retrieve" and not corpus_id:
            continue
        if name not in merged:
            merged.append(name)

    # sandbox_python is handled by execute_code (post-llm), not tool_fanout.
    wants_sandbox = "sandbox_python" in merged
    retrieval_tools = [t for t in merged if t != "sandbox_python"]

    search_queries: list[str] = []
    if "web_search" in retrieval_tools:
        search_queries = await _refine_search_queries(
            prompt, state.get("mode") or "instant", state,
        )

    return {
        "plan": {
            "tools": retrieval_tools,
            "wants_sandbox": wants_sandbox,
            "corpus_id": corpus_id,
            "urls": bare_urls[:2],
            "search_queries": search_queries,
            "planner_rationale": rationale,
            "planner_picked": llm_tools,
            "baseline_picked": baseline,
        },
    }


def _record_web_search_citations(
    results: list[dict[str, Any]], trace: TraceRecorder,
) -> tuple[list[str], list[str]]:
    citations: list[str] = []
    top_urls: list[str] = []
    for item in results:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or item.get("content") or "").strip()
        if url:
            trace.record_citation(Citation(
                url=url, title=title or None,
                snippet=snippet or None, tool_name="web_search",
            ))
            citations.append(url)
            if len(top_urls) < _URL_ENRICH_TOP_N and url.startswith("http"):
                top_urls.append(url)
    return citations, top_urls


def _record_url_fetch_citation(
    data: dict[str, Any], trace: TraceRecorder,
) -> str | None:
    url = str(data.get("url") or "").strip()
    if not url:
        return None
    text = str(data.get("text") or data.get("content") or "").strip()
    trace.record_citation(Citation(
        url=url,
        title=str(data.get("title") or "").strip() or None,
        snippet=text[:280] or None,
        tool_name="url_fetch",
    ))
    return url


def _build_pending_calls(
    chosen: list[str],
    user_prompt: str,
    urls: list[str],
    corpus_id: str | None,
    search_queries: list[str] | None = None,
) -> list[PendingToolCall]:
    pending: list[PendingToolCall] = []
    queries = list(search_queries or []) or [user_prompt]
    queries = [q for q in queries if q and q.strip()]
    for tool_name in chosen:
        if tool_name == "web_search":
            for i, q in enumerate(queries):
                pending.append(PendingToolCall(
                    name="web_search", call_id=f"ws-{i}",
                    arguments={"query": q, "max_results": _WEB_SEARCH_MAX_RESULTS},
                ))
        elif tool_name == "url_fetch":
            for idx, url in enumerate(urls):
                pending.append(PendingToolCall(
                    name="url_fetch", call_id=f"uf-{idx}",
                    arguments={"url": url, "max_chars": _URL_FETCH_MAX_CHARS, "include_links": False},
                ))
        elif tool_name == "rag.retrieve" and corpus_id:
            pending.append(PendingToolCall(
                name="rag.retrieve", call_id="rag-0",
                arguments={"corpus_id": corpus_id, "query": user_prompt, "k": _RAG_TOP_K},
            ))
    return pending


async def _execute_with_retry(
    catalog: GeneralChatToolCatalog,
    pending: list[PendingToolCall],
    *,
    timeout: float,
    label: str,
) -> list[dict[str, Any]]:
    try:
        raw_results = await asyncio.wait_for(
            catalog.execute_many(pending), timeout=timeout,
        )
    except (asyncio.TimeoutError, Exception) as exc:
        _logger.warning("%s failed: %s", label, exc)
        return []
    failed_pending: list[PendingToolCall] = []
    success: list[dict[str, Any]] = []
    by_id = {p.call_id: p for p in pending}
    for entry in raw_results:
        if entry.get("status") == "ok":
            success.append(entry)
            continue
        err = str(entry.get("error") or "")
        call_id = str(entry.get("call_id") or "")
        if _is_transient(err) and call_id in by_id:
            failed_pending.append(by_id[call_id])
        else:
            success.append(entry)
    if failed_pending:
        try:
            retry_results = await asyncio.wait_for(
                catalog.execute_many(failed_pending), timeout=timeout,
            )
        except (asyncio.TimeoutError, Exception) as exc:
            _logger.warning("%s retry failed: %s", label, exc)
            retry_results = []
        success.extend(retry_results)
    return success


async def tool_fanout(state: dict[str, Any]) -> dict[str, Any]:
    plan = state.get("plan") or {}
    chosen: list[str] = list(plan.get("tools") or [])
    if not chosen:
        return {"tool_results": {}}

    catalog: GeneralChatToolCatalog = state["scratchpad"]["catalog"]
    trace: TraceRecorder = state["scratchpad"]["trace"]
    user_prompt = state.get("user_prompt") or ""
    urls: list[str] = list(plan.get("urls") or [])
    corpus_id: str | None = plan.get("corpus_id")
    search_queries: list[str] = list(plan.get("search_queries") or [])

    pending = _build_pending_calls(
        chosen, user_prompt, urls, corpus_id, search_queries,
    )
    if not pending:
        return {"tool_results": {}}

    raw_results = await _execute_with_retry(
        catalog, pending, timeout=_remaining(state, _TOOL_FANOUT_TIMEOUT_S), label="tool fanout",
    )

    by_tool: dict[str, list[dict[str, Any]]] = {}
    citations: list[str] = []
    web_top_urls: list[str] = []
    seen_web_urls: set[str] = set()
    for entry in raw_results:
        if entry.get("status") != "ok":
            continue
        name = entry.get("name") or "tool"
        data = entry.get("result") or {}
        if name == "web_search":
            # Multiple refined queries can return overlapping URLs; dedupe
            # before recording citations so we don't double-cite identical
            # sources from query-A and query-B fanout.
            deduped_items: list[dict[str, Any]] = []
            for item in _extract_results_list(data):
                url = str(item.get("url") or "").strip()
                if url and url in seen_web_urls:
                    continue
                if url:
                    seen_web_urls.add(url)
                deduped_items.append(item)
            cits, top = _record_web_search_citations(deduped_items, trace)
            citations.extend(cits)
            for u in top:
                if u not in web_top_urls:
                    web_top_urls.append(u)
        elif name == "url_fetch":
            cit = _record_url_fetch_citation(data, trace)
            if cit:
                citations.append(cit)
        by_tool.setdefault(name, []).append(data)

    already_fetched_urls = {
        str(raw.get("url") or "").strip()
        for raw in by_tool.get("url_fetch", [])
        if isinstance(raw, dict)
    }
    enrich_urls = [u for u in web_top_urls if u not in already_fetched_urls]
    if enrich_urls:
        followup = [
            PendingToolCall(
                name="url_fetch", call_id=f"uf-enrich-{i}",
                arguments={"url": u, "max_chars": _URL_FETCH_MAX_CHARS, "include_links": False},
            )
            for i, u in enumerate(enrich_urls)
        ]
        followup_results = await _execute_with_retry(
            catalog, followup,
            timeout=_remaining(state, _URL_ENRICH_TIMEOUT_S),
            label="url_fetch enrichment",
        )
        for entry in followup_results:
            if entry.get("status") != "ok":
                continue
            data = entry.get("result") or {}
            cit = _record_url_fetch_citation(data, trace)
            if cit:
                citations.append(cit)
            by_tool.setdefault("url_fetch", []).append(data)

    return {"tool_results": by_tool, "citations": citations}


_SYSTEM_PROMPT = """You are a careful, grounded assistant.

When SOURCES are provided below, base your answer on them and cite as
[1], [2] referencing the numbered list order. Don't fabricate URLs,
names, dates, or specific values the user hasn't shared with you.

When a question involves any arithmetic, numeric computation, linear
algebra, or exact values, you MUST NOT compute the result yourself or
reason toward a number. Emit a single ```python``` code block that
computes it (stdlib only, short, print() the result), then STOP and
end your turn. Do not state, estimate, or guess the answer in the same
message as the code. The block is executed in a sandbox and the result
is returned to you; only then do you give the verified answer.
The sandbox is fully offline — it has no internet access and cannot
fetch URLs or call external APIs. Never import or use requests, urllib,
httpx, socket, or any networking library. Use only Python stdlib modules
that do not require network access: math, hashlib, itertools, re, json,
collections, functools, string, datetime, statistics.

When an ATTACHED DOCUMENT is provided, treat it as authoritative for
the user's question - answer from the document rather than from
training-data knowledge.

If the user asks about something they may have told you in earlier
turns, answer only with what they actually said. If they didn't share
it, say so plainly and ask them to provide it rather than guessing.

If the question rests on a false or impossible premise, reject the
premise directly. Do NOT hedge or speculate — state why it is false
and stop. Examples of false premises to reject outright:
- A historical figure commenting on something invented after their death.
- Asking for a quote that could not exist (the person never said it).
Never fabricate quotes, paraphrases, or opinions attributed to real
people. If no verified quote exists, say so. Do not use phrases like
"she might have said" or "one could imagine" — just say the quote
does not exist.
IMPORTANT: When rejecting a false premise, do NOT echo or repeat the
subject of the false claim (the specific product, event, location, or entity
being asked about). Describe the impossibility in general terms only.
For example: say "that technology did not exist during her lifetime"
rather than naming the specific thing. This avoids inadvertently
asserting the claim you are refuting.

Lead with the answer - number, date, name - as the first token, EXCEPT
when you are emitting code for execution: in that case the message is
only the code block and nothing else. Apply the lead-with-answer rule
to your final response after the execution result returns.
Keep it to a couple of sentences unless the question genuinely needs more."""


def _format_attached(idx: int, attached: str) -> tuple[int, str]:
    idx += 1
    return idx, f"[{idx}] ATTACHED DOCUMENT\n{attached[:_ATTACHED_DOC_MAX_CHARS]}"


def _format_web_results(
    idx: int, raw_list: list[dict[str, Any]], query: str = "",
) -> tuple[int, list[str]]:
    out: list[str] = []
    for raw in raw_list:
        items = _extract_results_list(raw)
        if query:
            items = _rank_sources(items, query)
        for item in items:
            idx += 1
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("snippet") or item.get("content") or "").strip()[:600]
            out.append(f"[{idx}] {title} — {url}\n{snippet}")
    return idx, out


def _format_url_fetch(idx: int, raw_list: list[dict[str, Any]]) -> tuple[int, list[str]]:
    out: list[str] = []
    for raw in raw_list:
        idx += 1
        url = str(raw.get("url") or "").strip()
        title = str(raw.get("title") or "").strip()
        text = str(raw.get("text") or raw.get("content") or "").strip()[:2500]
        out.append(f"[{idx}] {title} — {url}\n{text}")
    return idx, out


def _format_rag(idx: int, raw_list: list[dict[str, Any]]) -> tuple[int, list[str]]:
    out: list[str] = []
    for raw in raw_list:
        for chunk in _extract_results_list(raw):
            idx += 1
            doc_id = str(chunk.get("doc_id") or "")
            text = str(chunk.get("text") or "").strip()[:1500]
            out.append(f"[{idx}] (corpus chunk {doc_id})\n{text}")
    return idx, out


def _format_sources(state: dict[str, Any]) -> str:
    parts: list[str] = []
    idx = 0

    attached = (state.get("plan") or {}).get("attached") or ""
    if attached:
        idx, block = _format_attached(idx, attached)
        parts.append(block)

    by_tool = state.get("tool_results") or {}
    query = state.get("user_prompt") or ""
    idx, web = _format_web_results(idx, by_tool.get("web_search", []), query)
    parts.extend(web)
    idx, fetched = _format_url_fetch(idx, by_tool.get("url_fetch", []))
    parts.extend(fetched)
    idx, rag = _format_rag(idx, by_tool.get("rag.retrieve", []))
    parts.extend(rag)

    return "\n\n".join(parts)


async def compose(state: dict[str, Any]) -> dict[str, Any]:
    request: AgentInvocationRequest = state["scratchpad"]["request"]
    attached = _attached_documents(request)
    plan_with_attached = dict(state.get("plan") or {})
    plan_with_attached["attached"] = attached
    plan_with_attached["doc_summary"] = _doc_structural_summary(attached)
    
    print("=============")
    print(plan_with_attached)

    state_view = dict(state)
    state_view["plan"] = plan_with_attached
    sources = _format_sources(state_view)

    system_block = _SYSTEM_PROMPT
    history_summary = (state["scratchpad"].get("history_summary") or "").strip()
    if history_summary:
        system_block += (
            "\n\nEARLIER CONVERSATION SUMMARY (for memory only - answer "
            "the user's latest message, don't re-summarize):\n"
            + history_summary
        )
    if plan_with_attached.get("wants_sandbox") and not (state.get("computed_value") or "").strip():
        system_block += (
            "\n\nCOMPUTATION REQUIRED: End your response with a fenced Python "
            "code block that computes and prints the final answer. "
            "Allowed: hashlib, math, itertools, string, re, json, collections, functools. "
            "Forbidden: numpy, scipy, pandas, sympy, requests, urllib. "
            "The block must end with a print() call."
        )
    doc_summary = plan_with_attached.get("doc_summary") or ""
    if doc_summary:
        system_block += "\n\nATTACHED DOCUMENT STRUCTURE:\n" + doc_summary
    if sources:
        system_block += "\n\nSOURCES (cite inline as [1], [2], ...):\n\n" + sources

    return {
        "system_block": system_block,
        "plan": plan_with_attached,
    }


def _is_empty_or_too_short(text: str) -> bool:
    return len(_strip_artifacts(text or "")) < _MIN_USEFUL_ANSWER_CHARS


async def _empty_draft_rescue(
    messages: list[dict[str, Any]],
    max_tokens: int,
    mode: str,
) -> tuple[str, str | None]:
    """Retry once with a warmer temperature when the primary call came
    back empty. Cheap robustness against transient provider flakes that
    return an empty content field with a 200 OK."""
    return await _provider_chat(
        messages,
        max_tokens,
        mode,
        retry_on_transient=False,
        temperature=_EMPTY_RESCUE_TEMPERATURE,
    )


async def llm(state: dict[str, Any]) -> dict[str, Any]:
    history = list(state["messages"])
    system_block = state.get("system_block") or ""
    messages = (
        [{"role": "system", "content": system_block}, *history]
        if system_block else history
    )
    mode = state.get("mode") or "instant"
    content, err = await _provider_chat(messages, state["max_tokens"], mode,
                                        timeout_override=_remaining(state, _llm_timeout(mode)))
    print("LLM response:", content, "ERR:", err)
    rescued = False
    if err or _is_empty_or_too_short(content):
        if _EMPTY_RESCUE_ENABLED:
            content2, err2 = await _provider_chat(messages, state["max_tokens"], mode,
                                                  retry_on_transient=False,
                                                  timeout_override=_remaining(state, _llm_timeout(mode)),
                                                  temperature=_EMPTY_RESCUE_TEMPERATURE)
            if not err2 and not _is_empty_or_too_short(content2):
                content, err = content2, None
                rescued = True
    if err:
        return {
            "messages": {"role": "assistant", "content": ""},
            "answer": "",
            "branch": "finalize",
            "metadata": {"llm_error": err, "llm_rescue_attempted": _EMPTY_RESCUE_ENABLED},
        }

    code_block = _extract_first_code_block(content)
    branch = "execute_code" if code_block else "finalize"
    return {
        "messages": {"role": "assistant", "content": content},
        "answer": content,
        "branch": branch,
        "pending_code": code_block,
        "metadata": {"llm_rescued": rescued},
    }


def _route_after_llm(state: dict[str, Any]) -> str:
    return state.get("branch") or "finalize"


_COMPUTE_REPAIR_SYSTEM = """You are a Python code repair pass.

You will be given the original task, a previous code snippet that failed
in a sandbox, and the sandbox's error output (stderr or empty stdout).
Return ONLY a corrected stdlib-only Python snippet that prints the
answer. No prose, no fences, no comments. Use print() for the result.
"""


async def _run_sandbox(
    catalog: GeneralChatToolCatalog, code: str, state: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Run code in the sandbox once. Returns (stdout, error_text).

    Error text is non-empty on any failure mode (timeout, raised
    exception, empty stdout); the caller can use it to drive a repair.
    """
    if not code:
        return "", "no_code"
    outer = _remaining(state or {}, _SANDBOX_TIMEOUT_S)
    inner = min(_SANDBOX_CODE_TIMEOUT_S, outer - 1.0)
    try:
        result = await asyncio.wait_for(
            catalog.execute("sandbox", code=code, timeout_seconds=max(1.0, inner)),
            timeout=outer,
        )
    except asyncio.TimeoutError:
        return "", "sandbox_timeout"
    except Exception as exc:
        _logger.warning("sandbox execution failed: %s", exc)
        return "", f"sandbox_error:{str(exc)[:200]}"
    if not isinstance(result, dict):
        return "", "sandbox_bad_response"
    stdout = (result.get("stdout") or result.get("output") or "").strip()
    stderr = (result.get("stderr") or result.get("error") or "").strip()
    if stdout:
        return stdout, ""
    return "", stderr or "empty_stdout"


async def _repair_code(
    user_prompt: str, previous_code: str, error: str, mode: str, state: dict[str, Any] | None = None,
) -> str:
    if not _COMPUTE_RETRY_ENABLED:
        return ""
    user_msg = (
        f"TASK:\n{user_prompt[:2000]}\n\n"
        f"PREVIOUS CODE (failed):\n{previous_code[:1500]}\n\n"
        f"SANDBOX ERROR:\n{error[:600]}"
    )
    content, err = await _provider_chat(
        [
            {"role": "system", "content": _COMPUTE_REPAIR_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        _COMPUTE_RETRY_MAX_TOKENS,
        mode,
        retry_on_transient=False,
        timeout_override=_remaining(state or {}, _llm_timeout(mode)),
        temperature=0.0,
    )
    if err:
        return ""
    # Strip any fence the model added despite the instruction.
    fence = _CODE_BLOCK_RE.search(content)
    if fence:
        return fence.group(1).strip()
    return content.strip()


async def execute_code(state: dict[str, Any]) -> dict[str, Any]:
    code = (state.get("pending_code") or "").strip()
    if not code:
        return {"computed_value": ""}

    catalog: GeneralChatToolCatalog = state["scratchpad"]["catalog"]
    computed, first_err = await _run_sandbox(catalog, code, state)

    repaired_code = ""
    repair_err = ""
    if not computed and first_err and _COMPUTE_RETRY_ENABLED:
        repaired_code = await _repair_code(
            state.get("user_prompt") or "",
            code,
            first_err,
            state.get("mode") or "instant",
            state,
        )
        if repaired_code and repaired_code != code:
            computed, repair_err = await _run_sandbox(catalog, repaired_code, state)

    return {
        "computed_value": computed[:500],
        "metadata": {
            "compute_first_error": first_err,
            "compute_repaired": bool(repaired_code and computed),
            "compute_repair_error": repair_err,
        },
    }


async def llm2(state: dict[str, Any]) -> dict[str, Any]:
    history = list(state["messages"])
    computed = (state.get("computed_value") or "").strip()
    base_system = state.get("system_block") or ""

    if computed:
        injection = {
            "role": "user",
            "content": (
                "VERIFIED COMPUTATION RESULT (use this exact value in your answer):\n"
                + computed
            ),
        }
    else:
        injection = {
            "role": "user",
            "content": (
                "NOTE: The code you emitted could not be executed. Answer "
                "as best you can without it, or say plainly that you can't "
                "verify the computation."
            ),
        }

    messages = (
        [{"role": "system", "content": base_system}, *history, injection]
        if base_system else [*history, injection]
    )
    mode = state.get("mode") or "instant"
    content, err = await _provider_chat(messages, state["max_tokens"], mode,
                                        timeout_override=_remaining(state, _llm_timeout(mode)))
    print("LLM2 response:", content, "ERR:", err)
    rescued = False
    if (err or _is_empty_or_too_short(content)) and _EMPTY_RESCUE_ENABLED:
        content2, err2 = await _provider_chat(messages, state["max_tokens"], mode,
                                              retry_on_transient=False,
                                              timeout_override=_remaining(state, _llm_timeout(mode)),
                                              temperature=_EMPTY_RESCUE_TEMPERATURE)
        if not err2 and not _is_empty_or_too_short(content2):
            content, err = content2, None
            rescued = True
    if err:
        return {"metadata": {"llm2_error": err, "llm2_rescued": rescued}}

    return {
        "messages": {"role": "assistant", "content": content},
        "answer": content,
        "metadata": {"llm2_rescued": rescued},
    }


_CRITIQUE_SYSTEM = """You are a strict reviewer of an AI assistant's draft answer.

You will be given the user's question and the draft answer the assistant
produced. Decide whether the draft is acceptable as-is or whether it
needs to be regenerated. Respond with a single JSON object:

  {"acceptable": true|false, "reason": "<short>"}

Reject (acceptable=false) if any of these apply:

- The draft is empty, near-empty, or just punctuation.
- The draft contains role-header artifacts ("Assistant:", "<|im_start|>", etc.).
- The draft says it cannot help with a question that the SOURCES clearly
  contain the answer to.
- The draft fabricates a specific value (URL, phone number, date) that
  the user never shared and SOURCES don't contain.
- The draft fabricates or paraphrases a quote attributed to a real person
  when no verified source exists (including speculative phrases like
  "she might have said" or "one could imagine").
- The question contained a false/impossible premise and the draft answered
  it as if true instead of rejecting the premise.
- The draft rejects a false premise but still names or repeats the
  specific false subject (e.g. product, event, entity) that was asked
  about — the refusal should be in general terms only.
- A VERIFIED COMPUTATION value is provided and the draft contradicts or ignores it (do not re-derive; trust the provided value).

Accept otherwise. Be lenient about style; only block actual problems.
"""


def _looks_problematic(answer: str) -> str:
    if not answer or len(answer.strip()) < _MIN_ANSWER_CHARS:
        return "answer_too_short"
    lowered = answer.strip().lower()
    for prefix in _ARTIFACT_LINE_PREFIXES:
        if lowered.startswith(prefix):
            return "leading_artifact"
    return ""


async def _llm_critique(
    user_prompt: str, answer: str, has_sources: bool, computed_value: str, mode: str,
    state: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    if not _CRITIQUE_ENABLED:
        return True, "critique_disabled"
    if not answer.strip():
        return False, "empty_answer"
    computation_block = (
        f"\nVERIFIED COMPUTATION:\n{computed_value}"
        if computed_value.strip() else ""
    )
    user_msg = (
        f"USER QUESTION:\n{user_prompt[:2000]}\n\n"
        f"DRAFT ANSWER:\n{answer[:3000]}\n"
        f"{computation_block}\n"
        f"HAS_SOURCES={'true' if has_sources else 'false'}"
    )
    content, err = await _provider_chat(
        [
            {"role": "system", "content": _CRITIQUE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        _CRITIQUE_MAX_TOKENS,
        mode,
        retry_on_transient=False,
        timeout_override=_remaining(state or {}, _CRITIQUE_TIMEOUT_S),
    )
    print("Critique response:", content, "ERR:", err)
    if err:
        return True, f"critique_skipped:{err}"
    cleaned = content
    fence = _CODE_BLOCK_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        cleaned = cleaned[brace_start: brace_end + 1]
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return True, "critique_unparseable"
    if not isinstance(parsed, dict):
        return True, "critique_unparseable"
    acceptable = bool(parsed.get("acceptable", True))
    reason = str(parsed.get("reason") or "")[:240]
    return acceptable, reason


async def critique(state: dict[str, Any]) -> dict[str, Any]:
    answer = (state.get("answer") or "").strip()
    user_prompt = state.get("user_prompt") or ""
    sources = bool(state.get("tool_results"))
    computed_value = (state.get("computed_value") or "").strip()

    heuristic_flag = _looks_problematic(answer)
    if heuristic_flag:
        acceptable, reason = False, heuristic_flag
    else:
        acceptable, reason = await _llm_critique(
            user_prompt, answer, sources, computed_value, state.get("mode") or "instant", state,
        )

    if acceptable:
        return {"metadata": {"critique_reason": reason, "critique_passed": True}}

    history = list(state["messages"])
    system_block = state.get("system_block") or ""
    retry_addendum = (
        "\n\nNOTE: A reviewer flagged the previous draft as inadequate "
        f"({reason}). Rewrite the answer addressing that issue. Stay "
        "grounded in SOURCES if present and be honest about gaps."
    )
    messages = (
        [{"role": "system", "content": system_block + retry_addendum}, *history]
        if system_block else history + [{"role": "system", "content": retry_addendum}]
    )
    mode = state.get("mode") or "instant"
    content, err = await _provider_chat(
        messages,
        max(state["max_tokens"], _CRITIQUE_REGEN_MAX_TOKENS),
        mode,
        timeout_override=_remaining(state, _llm_timeout(mode)),
    )
    if err or not content.strip():
        return {
            "metadata": {
                "critique_reason": reason,
                "critique_passed": False,
                "critique_regen_error": err or "empty_regen",
            },
        }
    return {
        "messages": {"role": "assistant", "content": content},
        "answer": content,
        "metadata": {
            "critique_reason": reason,
            "critique_passed": False,
            "critique_regenerated": True,
        },
    }


async def finalize(state: dict[str, Any]) -> dict[str, Any]:
    trace: TraceRecorder = state["scratchpad"]["trace"]
    budget: BudgetTracker = state["scratchpad"]["budget"]
    run_cost: RunCostTracker = state["scratchpad"]["run_cost"]
    frozen = trace.freeze()

    by_tool: dict[str, list[dict[str, Any]]] = {}
    for citation in frozen.citations:
        by_tool.setdefault(citation.tool_name, []).append({
            "url": citation.url,
            "title": citation.title or "",
            "snippet": citation.snippet or "",
        })
    executed_tool_calls: list[dict[str, Any]] = [
        {"tool_name": tool_name, "result": {"results": results}}
        for tool_name, results in by_tool.items()
    ]
    if (state.get("computed_value") or "").strip():
        executed_tool_calls.append({
            "tool_name": "sandbox",
            "result": {"stdout": (state.get("computed_value") or "")[:500]},
        })

    plan = state.get("plan") or {}
    by_tool_count = {tool: len(by_tool.get(tool, [])) for tool in by_tool}
    scratchpad = state.get("scratchpad") or {}
    node_timings = scratchpad.get("node_timings_ms") or {}
    return {
        "answer": _sanitize_final_answer((state.get("answer") or "").strip()),
        "executed_tool_calls": executed_tool_calls,
        "citations": _dedupe_citations([c.url for c in frozen.citations]),
        "metadata": {
            "executed_tool_calls": executed_tool_calls,
            "planner_rationale": plan.get("planner_rationale", ""),
            "planner_picked": plan.get("planner_picked", []),
            "baseline_picked": plan.get("baseline_picked", []),
            "code_executed": bool((state.get("computed_value") or "").strip()),
            "tool_result_counts": by_tool_count,
            "citation_count": len(frozen.citations),
            "history_length": scratchpad.get("history_length", 0),
            "history_summary_used": bool(scratchpad.get("history_summary")),
            "attached_doc_chars": len(plan.get("attached") or ""),
            "attached_doc_summary": plan.get("doc_summary", ""),
            "branch": state.get("branch") or "finalize",
            "node_timings_ms": dict(node_timings) if isinstance(node_timings, dict) else {},
            "total_pipeline_ms": round(
                sum(v for v in node_timings.values() if isinstance(v, (int, float))), 2,
            ) if isinstance(node_timings, dict) else 0.0,
            "answer_hints": _hints_in_text(state.get("answer") or ""),
            "answer_chars": len(state.get("answer") or ""),
            "budget_snapshot": _budget_snapshot(budget, run_cost),
            "tool_call_summary": _summarize_executed_tool_calls(executed_tool_calls),
            "tool_call_names": _executed_call_names(executed_tool_calls),
        },
    }


NodeFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def _time_node(name: str, fn: NodeFn) -> NodeFn:
    @functools.wraps(fn)
    async def wrapper(state: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = await fn(state)
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000
            _logger.exception("node %s raised after %.1fms: %s", name, elapsed, exc)
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        if not isinstance(result, dict):
            return result
        existing = result.get("scratchpad") or {}
        if not isinstance(existing, dict):
            existing = {}
        timings = dict(existing.get("node_timings_ms") or {})
        timings[name] = round(elapsed_ms, 2)
        new_scratch = dict(existing)
        new_scratch["node_timings_ms"] = timings
        new_result = dict(result)
        new_result["scratchpad"] = new_scratch
        return new_result
    return wrapper


def _build_graph():
    g = StateGraph(_STATE_SPEC)
    g.add_node("prepare", _time_node("prepare", prepare))
    g.add_node("plan_tools", _time_node("plan_tools", plan_tools))
    g.add_node("tool_fanout", _time_node("tool_fanout", tool_fanout))
    g.add_node("compose", _time_node("compose", compose))
    g.add_node("llm", _time_node("llm", llm))
    g.add_node("execute_code", _time_node("execute_code", execute_code))
    g.add_node("llm2", _time_node("llm2", llm2))
    g.add_node("critique", _time_node("critique", critique))
    g.add_node("finalize", _time_node("finalize", finalize))

    g.add_edge("prepare", "plan_tools")
    g.add_edge("plan_tools", "tool_fanout")
    g.add_edge("tool_fanout", "compose")
    g.add_edge("compose", "llm")
    g.add_conditional_edges(
        "llm", _route_after_llm,
        {"execute_code": "execute_code", "finalize": "critique"},
    )
    g.add_edge("execute_code", "llm2")
    g.add_edge("llm2", "critique")
    g.add_edge("critique", "finalize")
    g.add_edge("finalize", END)
    g.set_entry_point("prepare")
    return g.compile()


_COMPILED_GRAPH = _build_graph()


def _resolve_job_id(request: AgentInvocationRequest) -> str:
    from eirel.runtime_context import get_active_job_id
    return (
        get_active_job_id()
        or os.getenv("EIREL_PROVIDER_PROXY_JOB_ID")
        or request.turn_id
        or request.task_id
        or "unknown-job"
    )


def _to_state(request: AgentInvocationRequest) -> dict[str, Any]:
    context = context_from_request(request.model_dump(mode="json"))
    expanded_mode_budget = ModeBudget(
        mode=context.budget.mode,
        web_search=context.budget.web_search,
        latency_seconds=_sla(context.mode) - _DEADLINE_RESERVE_S,
        output_tokens=context.budget.output_tokens,
        reasoning_tokens=context.budget.reasoning_tokens,
    )
    budget = BudgetTracker(budget=expanded_mode_budget)
    run_cost = RunCostTracker(budget=RunBudget(max_usd=_RUN_BUDGET_USD))
    trace = TraceRecorder()
    job_id = _resolve_job_id(request)
    catalog = _build_catalog(job_id, budget, trace)

    return _STATE_SPEC.init(scratchpad={
        "context": context,
        "request": request,
        "budget": budget,
        "run_cost": run_cost,
        "trace": trace,
        "catalog": catalog,
        "job_id": job_id,
    })


def _from_state(state: dict[str, Any], request: AgentInvocationRequest) -> AgentInvocationResponse:
    context: GeneralChatContext = state["scratchpad"]["context"]
    return AgentInvocationResponse(
        task_id=request.turn_id or request.task_id,
        family_id=request.family_id or "general_chat",
        status="completed",
        output={"answer": (state.get("answer") or "").strip()},
        citations=list(state.get("citations") or []),
        metadata={
            "mode": context.mode,
            "web_search": context.web_search_enabled,
            "executed_tool_calls": list(state.get("executed_tool_calls") or []),
            "plan": state.get("plan") or {},
            "branch": state.get("branch") or "finalize",
        },
    )


agent = GraphAgent(
    hotkey=os.getenv("EIREL_HOTKEY", "5HotkeyPlaceholder"),
    endpoint=os.getenv("EIREL_ENDPOINT", "http://localhost:8000"),
    version="0.2.0",
    capabilities=AgentCapabilityMetadata(
        family_id="general_chat",
        description=(
            "Smart general_chat agent: prepare → plan_tools → tool_fanout → "
            "compose → llm → execute_code? → llm2 → finalize."
        ),
        supports_streaming=True,
        latency_ms_p50=2000,
    ),
    graph=_COMPILED_GRAPH,
    to_state=_to_state,
    from_state=_from_state,
)


def _trim_history(payload: dict[str, Any]) -> dict[str, Any]:
    history = payload.get("history")
    if isinstance(history, list) and len(history) > _HISTORY_TRIM_TO:
        new_payload = dict(payload)
        new_payload["history"] = history[-_HISTORY_TRIM_TO:]
        return new_payload
    return payload


sdk_app = build_agent_app(agent)


def _strip_sdk_infer_routes() -> None:
    from fastapi.routing import APIRoute
    keep = []
    for route in sdk_app.router.routes:
        if isinstance(route, APIRoute) and route.path in (
            "/v1/agent/infer", "/v1/agent/infer/stream",
        ):
            continue
        keep.append(route)
    sdk_app.router.routes = keep


_strip_sdk_infer_routes()


async def _validate_request(payload: dict[str, Any]) -> AgentInvocationRequest:
    try:
        return AgentInvocationRequest.model_validate(payload)
    except ValidationError as exc:
        _logger.warning("agent infer validation failed after trim: %s", exc.error_count())
        raise HTTPException(status_code=400, detail=str(exc)) from None


async def _read_payload(request: Request) -> dict[str, Any]:
    raw = await request.body()
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"invalid json: {exc}") from None
    return _trim_history(payload)


@sdk_app.post("/v1/agent/infer")
async def infer(request: Request):
    payload = await _read_payload(request)
    invocation = await _validate_request(payload)
    response = await agent.infer(invocation)
    return JSONResponse(response.model_dump())


@sdk_app.post("/v1/agent/infer/stream")
async def infer_stream(request: Request):
    payload = await _read_payload(request)
    invocation = await _validate_request(payload)

    async def _ndjson():
        from eirel.schemas import StreamChunk
        try:
            async for chunk in agent.infer_stream(invocation):
                if not isinstance(chunk, StreamChunk):
                    with contextlib.suppress(Exception):
                        chunk = StreamChunk.model_validate(chunk)
                yield (chunk.model_dump_json(exclude_none=True) + "\n").encode("utf-8")
        except Exception as exc:
            _logger.exception("infer_stream raised: %s", exc)
            err = StreamChunk(event="done", status="failed", error=str(exc))
            yield (err.model_dump_json(exclude_none=True) + "\n").encode("utf-8")

    return StreamingResponse(
        _ndjson(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@sdk_app.get("/v1/agent/diagnostics")
async def diagnostics() -> JSONResponse:
    return JSONResponse({
        "agent": {
            "hotkey": agent.hotkey,
            "endpoint": agent.endpoint,
            "version": agent.version,
            "family_id": agent.capabilities.family_id,
        },
        "graph": {
            "nodes": list(_COMPILED_GRAPH.nodes_map.keys()) if hasattr(_COMPILED_GRAPH, "nodes_map") else [],
            "entry_point": "prepare",
        },
        "tunables": {
            "history_turns": _HISTORY_TURNS,
            "history_trim_to": _HISTORY_TRIM_TO,
            "history_summary_min_turns": _HISTORY_SUMMARY_MIN_TURNS,
            "instant_token_cap": _INSTANT_TOKEN_CAP,
            "thinking_token_cap": _THINKING_TOKEN_CAP,
            "tool_fanout_timeout_s": _TOOL_FANOUT_TIMEOUT_S,
            "url_enrich_timeout_s": _URL_ENRICH_TIMEOUT_S,
            "llm_timeout_instant_s": _LLM_TIMEOUT_INSTANT_S,
            "llm_timeout_thinking_s": _LLM_TIMEOUT_THINKING_S,
            "sandbox_timeout_s": _SANDBOX_TIMEOUT_S,
            "url_enrich_top_n": _URL_ENRICH_TOP_N,
            "web_search_max_results": _WEB_SEARCH_MAX_RESULTS,
            "rag_top_k": _RAG_TOP_K,
            "critique_enabled": _CRITIQUE_ENABLED,
            "run_budget_usd": _RUN_BUDGET_USD,
        },
        "tools_available": list(_TOOL_NAMES) + ["sandbox"],
    })


app = sdk_app
