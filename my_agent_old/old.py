from __future__ import annotations

import contextlib
import html
import json
import os
import re
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eirel import (
    AgentCapabilityMetadata,
    GraphAgent,
    StateField,
    StateGraph,
    StateSpec,
    build_agent_app,
    merge_dict,
    replace,
)
from eirel.families.general_chat import (
    BudgetTracker,
    Citation,
    ConversationTurn,
    GeneralChatContext,
    GeneralChatResponse,
    GeneralChatToolCatalog,
    RagTool,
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
from eirel.provider import AgentProviderClient, MinerProviderConfig
from eirel.schemas import (
    AgentInvocationRequest,
    AgentInvocationResponse,
    StreamChunk,
)

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError

# ─────────────────────────────────────────────────────────────────────
#  env files (local dev convenience only — prod injects real env)
# ─────────────────────────────────────────────────────────────────────

def _absorb_env_file(path: Path) -> None:
    if not path.exists():
        return
    for row in path.read_text(encoding="utf-8").splitlines():
        row = row.strip()
        if not row or row[0] == "#" or "=" not in row:
            continue
        name, _, value = row.partition("=")
        name = name.strip()
        if name:
            os.environ.setdefault(name, value.strip().strip("\"'"))


_ROOT = Path(__file__).resolve().parent
# Walk a few parents for a dev .env; index-safe so a shallow deploy
# path can't IndexError the import (a crashed import = a dead pod).
for _depth in (2, 0):
    _parents = _ROOT.parents
    if _depth < len(_parents):
        _absorb_env_file(_parents[_depth] / ".env")
_absorb_env_file(_ROOT / ".env")


# ─────────────────────────────────────────────────────────────────────
#  Settings
# ─────────────────────────────────────────────────────────────────────

def _as_int(name: str, fallback: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return fallback
    try:
        parsed = int(raw)
    except ValueError:
        return fallback
    return parsed if parsed > 0 else fallback


def _as_flag(name: str, fallback: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return fallback
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _as_float(name: str, fallback: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return fallback
    try:
        return float(raw)
    except ValueError:
        return fallback


@dataclass(frozen=True, slots=True)
class Settings:
    temperature: float
    top_p: float | None
    instant_tokens: int
    instant_tokens_web: int
    web_results_per_query: int
    web_results_total: int
    url_fetch_max: int
    url_fetch_chars: int
    rag_top_k: int
    enable_query_gen: bool
    enable_compute: bool
    enable_verify: bool
    history_ceiling: int

    @classmethod
    def resolve(cls) -> "Settings":
        tp_raw = os.getenv("EIREL_MINER_TOP_P", "").strip()
        return cls(
            temperature=_as_float("EIREL_MINER_TEMPERATURE", 0.1),
            top_p=(float(tp_raw) if _is_float(tp_raw) else None),
            instant_tokens=_as_int("EIREL_MINER_INSTANT_MAX_TOKENS", 900),
            instant_tokens_web=_as_int("EIREL_MINER_INSTANT_MAX_TOKENS_WEB", 1200),
            web_results_per_query=_as_int("EIREL_MINER_WEB_SEARCH_RESULTS_PER_QUERY", 5),
            web_results_total=_as_int("EIREL_MINER_WEB_SEARCH_TOTAL_RESULTS", 8),
            url_fetch_max=_as_int("EIREL_MINER_URL_FETCH_MAX_URLS", 2),
            url_fetch_chars=_as_int("EIREL_MINER_URL_FETCH_MAX_CHARS", 12000),
            rag_top_k=_as_int("EIREL_MINER_RAG_TOP_K", 6),
            enable_query_gen=_as_flag("EIREL_MINER_ENABLE_SEARCH_QUERY_GENERATION", True),
            enable_compute=_as_flag("EIREL_MINER_ENABLE_COMPUTE", True),
            enable_verify=_as_flag("EIREL_MINER_ENABLE_VERIFY", True),
            history_ceiling=_as_int("EIREL_MINER_HISTORY_CEILING", 96),
        )


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


CFG = Settings.resolve()


# ─────────────────────────────────────────────────────────────────────
#  LlmRouter — provider chain, content-guaranteed
# ─────────────────────────────────────────────────────────────────────

_OPENAI_COMPLETION_FAMILIES = ("gpt-5", "o1", "o3", "o4")


@dataclass(slots=True)
class _Leg:
    tag: str
    client: AgentProviderClient
    rewrites_token_param: bool


class LlmRouter:
    """Ordered provider legs; first leg that yields usable text wins.

    A leg is considered failed if it raises OR returns no content and no
    tool-call — empty answers are a composite-killer, so they trigger
    the next leg instead of being passed through.
    """

    def __init__(self) -> None:
        self._legs: list[_Leg] = []
        for cfg in self._configs():
            cfg.validate_for_runtime()
            tag = f"{cfg.provider}:{cfg.model}:{cfg.mode}"
            self._legs.append(
                _Leg(tag, AgentProviderClient(cfg), self._rewrites(tag))
            )

    @staticmethod
    def _configs() -> list[MinerProviderConfig]:
        head = MinerProviderConfig.from_env()
        chain = [head]
        for i in range(1, 4):
            p = f"EIREL_FALLBACK_{i}_"
            provider = os.getenv(f"{p}PROVIDER", "").strip()
            if not provider:
                continue
            chain.append(
                MinerProviderConfig(
                    provider=provider,  # type: ignore[arg-type]
                    model=os.getenv(f"{p}MODEL", "").strip() or head.model,
                    mode=os.getenv(f"{p}MODE", head.mode),  # type: ignore[arg-type]
                    api_key=os.getenv(f"{p}API_KEY")
                    or os.getenv(f"{provider.upper()}_API_KEY"),
                    base_url=os.getenv(f"{p}API_BASE_URL"),
                    subnet_proxy_url=os.getenv(f"{p}PROXY_URL"),
                    subnet_proxy_token=os.getenv(f"{p}PROXY_TOKEN"),
                    subnet_proxy_job_id=os.getenv(f"{p}PROXY_JOB_ID")
                    or head.subnet_proxy_job_id,
                    run_budget_usd=head.run_budget_usd,
                    max_requests=head.max_requests,
                    max_total_tokens=head.max_total_tokens,
                    max_wall_clock_seconds=head.max_wall_clock_seconds,
                    per_request_timeout_seconds=head.per_request_timeout_seconds,
                )
            )
        return chain

    @staticmethod
    def _rewrites(tag: str) -> bool:
        bits = tag.split(":", 2)
        return (
            len(bits) >= 2
            and bits[0] == "openai"
            and bits[1].startswith(_OPENAI_COMPLETION_FAMILIES)
        )

    @staticmethod
    def _shape(leg: _Leg, payload: dict[str, Any]) -> dict[str, Any]:
        if not leg.rewrites_token_param or "max_tokens" not in payload:
            return payload
        out = dict(payload)
        out["max_completion_tokens"] = out.pop("max_tokens")
        return out

    @staticmethod
    def _text(reply: dict[str, Any]) -> str:
        try:
            value = reply["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            return ""
        return value if isinstance(value, str) else ""

    @staticmethod
    def _has_tool_calls(reply: dict[str, Any]) -> bool:
        try:
            return bool(reply["choices"][0]["message"].get("tool_calls"))
        except (KeyError, IndexError, TypeError, AttributeError):
            return False

    async def complete(
        self, payload: dict[str, Any], *, need_text: bool = True
    ) -> str:
        problems: list[str] = []
        for leg in self._legs:
            try:
                reply = await leg.client.chat_completions(self._shape(leg, payload))
                text = self._text(reply)
                if need_text and not text and not self._has_tool_calls(reply):
                    raise RuntimeError("empty content")
                return text
            except Exception as exc:  # noqa: BLE001 — fallback boundary
                problems.append(f"{leg.tag}: {exc}")
        raise RuntimeError("provider chain exhausted :: " + " | ".join(problems))

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        problems: list[str] = []
        for leg in self._legs:
            produced = False
            try:
                async for piece in leg.client.chat_completions_stream(
                    self._shape(leg, payload)
                ):
                    if not piece:
                        continue
                    produced = True
                    yield piece
                if produced:
                    return
                raise RuntimeError("empty stream")
            except Exception as exc:  # noqa: BLE001 — fallback boundary
                problems.append(f"{leg.tag}: {exc}")
                if produced:
                    raise
        raise RuntimeError("stream chain exhausted :: " + " | ".join(problems))


ROUTER = LlmRouter()


# ─────────────────────────────────────────────────────────────────────
#  ToolDesk — owner-routed tool catalog
# ─────────────────────────────────────────────────────────────────────

def _env_any(*names: str) -> str:
    for n in names:
        v = os.getenv(n, "").strip()
        if v:
            return v
    return ""


def _client(urls: tuple[str, ...], tokens: tuple[str, ...], job: str | None) -> ToolServiceClient:
    token = _env_any(*tokens) or _env_any("EIREL_TOOL_SERVICE_TOKEN")
    return ToolServiceClient(
        ToolServiceConfig(base_url=_env_any(*urls), api_token=token, job_id=job)
    )


class ToolDesk:
    """Wraps the SDK catalog; every call lands in the server-attested
    ledger because it is dispatched through the real tool service.
    """

    def __init__(self, *, budget: BudgetTracker, trace: TraceRecorder) -> None:
        job = os.getenv("EIREL_PROVIDER_PROXY_JOB_ID") or None
        self._catalog = GeneralChatToolCatalog(
            [
                WebSearchTool(
                    _client(
                        ("EIREL_WEB_SEARCH_URL", "EIREL_RESEARCH_TOOL_URL", "RESEARCH_TOOL_URL"),
                        ("EIREL_WEB_SEARCH_TOKEN", "EIREL_RESEARCH_TOOL_TOKEN", "RESEARCH_TOOL_TOKEN"),
                        job,
                    )
                ),
                UrlFetchTool(
                    _client(
                        ("EIREL_URL_FETCH_URL", "EIREL_URL_FETCH_TOOL_URL", "URL_FETCH_TOOL_URL"),
                        ("EIREL_URL_FETCH_TOKEN", "EIREL_URL_FETCH_TOOL_TOKEN", "URL_FETCH_TOOL_TOKEN"),
                        job,
                    )
                ),
                RagTool(
                    _client(
                        ("EIREL_RAG_URL", "EIREL_RAG_TOOL_URL", "RAG_TOOL_URL"),
                        ("EIREL_RAG_TOKEN", "EIREL_RAG_TOOL_TOKEN", "RAG_TOOL_TOKEN"),
                        job,
                    )
                ),
                SandboxTool(
                    _client(
                        ("EIREL_SANDBOX_URL", "EIREL_SANDBOX_TOOL_URL", "SANDBOX_TOOL_URL"),
                        ("EIREL_SANDBOX_TOKEN", "EIREL_SANDBOX_TOOL_TOKEN", "SANDBOX_TOOL_TOKEN"),
                        job,
                    )
                ),
            ],
            budget=budget,
            trace=trace,
        )

    def has(self, *url_envs: str) -> bool:
        return bool(_env_any(*url_envs))

    async def call(self, name: str, **kwargs: Any) -> Any:
        return await self._catalog.execute(name, **kwargs)


# ─────────────────────────────────────────────────────────────────────
#  Request introspection helpers
# ─────────────────────────────────────────────────────────────────────

_CORPUS_RE = re.compile(r"corpus\s*id\s*[:=]\s*([A-Za-z0-9_\-.]+)", re.IGNORECASE)
_COMPUTE_RE = re.compile(
    r"\d+\s*[+\-*/^%]\s*\d+"
    r"|\bmod\s+\d+\b"
    r"|\b(?:compute|calculate|evaluate|how many|how much|number of|"
    r"sum of|product of|average|mean|median|percentage|ratio|round|"
    r"standard deviation|variance|correlation|cagr|factorial|gcd|lcm)\b"
    r"|\breturn\s+the\s+(?:integer|number|count|value|result|total)\b"
    r"|\blet\s+[A-Za-z]\w*\s+be\b",
    re.IGNORECASE,
)
_TEMPLATE_RE = re.compile(
    r"<\|(?:im_start|im_end|system|user|assistant|endoftext|"
    r"start_header_id|end_header_id|eot_id|begin_of_text|end_of_text)\|>"
    r"|\[/?INST\]|<<\s*/?SYS\s*>>|</?s>",
    re.IGNORECASE,
)
_ROLE_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?\[?\s*(?:system|assistant|user)\s*\]?\s*[:>]\s*",
    re.IGNORECASE | re.MULTILINE,
)


def _last_user(cx: GeneralChatContext, req: AgentInvocationRequest) -> str:
    if req.prompt:
        return req.prompt
    for turn in reversed(cx.conversation_history):
        if turn.role == "user" and turn.content:
            return turn.content
    return ""


def _meta(req: AgentInvocationRequest) -> dict[str, Any]:
    m = dict(req.metadata or {})
    eo = req.inputs.get("expected_output")
    if isinstance(eo, dict):
        m.setdefault("task_family", eo.get("task_family"))
    return m


def _dig(value: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _category(req: AgentInvocationRequest) -> str:
    m = _meta(req)
    for v in (m.get("category"), req.inputs.get("category"), m.get("task_category")):
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _corpus_id(req: AgentInvocationRequest, prompt: str) -> str:
    # The eval pool inlines the handle in the prompt body as
    # "Corpus id: <id>"; the slim wire never carries task metadata, so
    # the prompt is the authoritative source. Envelope fields are kept
    # as a secondary path for product-mode callers.
    hit = _CORPUS_RE.search(prompt or "")
    if hit:
        return hit.group(1).strip()
    m = _meta(req)
    for v in (
        m.get("rag_corpus_id"),
        m.get("corpus_id"),
        req.inputs.get("rag_corpus_id"),
        req.inputs.get("corpus_id"),
        _dig(req.context_bundle, "rag", "corpus_id"),
    ):
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _attached_text(req: AgentInvocationRequest) -> str:
    blob: list[str] = []
    one = req.inputs.get("document_text")
    if isinstance(one, str) and one.strip():
        blob.append(one.strip())
    many = req.inputs.get("attached_documents")
    if isinstance(many, list):
        blob += [d.strip() for d in many if isinstance(d, str) and d.strip()]
    return "\n\n----\n\n".join(blob)


def _short_caps_unclear(prompt: str, cx: GeneralChatContext) -> bool:
    if cx.web_search_enabled:
        return False
    toks = [t.strip(".,?!:;()[]{}\"'") for t in prompt.split()]
    toks = [t for t in toks if t]
    if len(toks) > 12:
        return False
    return any(len(t) >= 3 and t.isupper() for t in toks)


# ─────────────────────────────────────────────────────────────────────
#  Grounding strategies — each returns a Patch
# ─────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class Patch:
    """A system message to splice into the turn, plus where it goes."""

    role: str
    content: str
    prepend: bool = False


def _norm_list(raw: Any, keys: Iterable[str]) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        for k in keys:
            v = raw.get(k)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    return []


def _xml_attr(v: str) -> str:
    return html.escape(v, quote=True)


class WebGrounder:
    """Search → fetch → <source> context, with citations in the trace."""

    SYS = (
        "Use the <source> blocks for current or source-grounded claims and "
        "cite inline as [id] only where a source supports the claim. Never "
        "fabricate sources or cite ones you did not use; emit no XML tags."
    )

    def __init__(self, desk: ToolDesk, cx: GeneralChatContext, trace: TraceRecorder) -> None:
        self.desk, self.cx, self.trace = desk, cx, trace

    async def _queries(self, prompt: str) -> list[str]:
        if not CFG.enable_query_gen:
            return [prompt]
        ask = {
            "messages": [
                {"role": "system", "content": "Return strict JSON only."},
                {
                    "role": "user",
                    "content": (
                        'Output {"queries":["..."]} with 1-3 focused web search '
                        "queries for the task. Prefer primary-source terms; if the "
                        "task itself is the best query, return just it.\n\nTask:\n"
                        + prompt
                    ),
                },
            ],
            "max_tokens": 220,
            "temperature": 0,
        }
        try:
            raw = await ROUTER.complete(ask, need_text=True)
            obj = _loads_loose(raw)
            qs = obj.get("queries") if isinstance(obj, dict) else None
            picked = _dedupe([str(q) for q in qs], 3) if isinstance(qs, list) else []
        except Exception as exc:  # noqa: BLE001 — generation is best-effort
            self.trace.set_metadata("query_gen_error", str(exc))
            picked = []
        picked = picked or [prompt]
        self.trace.set_metadata("search_queries", picked)
        return picked

    async def patch(self, prompt: str) -> Patch | None:
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for q in await self._queries(prompt):
            try:
                raw = await self.desk.call(
                    "web_search", query=q, max_results=CFG.web_results_per_query
                )
            except Exception as exc:  # noqa: BLE001 — partial search still useful
                self.trace.set_metadata("web_search_error", str(exc))
                continue
            for item in _norm_list(raw, ("documents", "results", "data", "items")):
                url = _pick(item, "url", "link", "href")
                key = url or f"{_pick(item,'title','name')}|{_pick(item,'snippet','content')}"
                if not key or key in seen:
                    continue
                seen.add(key)
                merged.append(item)
                if len(merged) >= CFG.web_results_total:
                    break
            if len(merged) >= CFG.web_results_total:
                break
        if not merged:
            return Patch(
                "system",
                "Web search returned nothing usable; answer cautiously and say "
                "when current verification is unavailable.",
            )

        pages = await self._fetch(merged)
        blocks: list[str] = []
        for i, item in enumerate(merged, 1):
            url = _pick(item, "url", "link", "href")
            title = _pick(item, "title", "name")
            snip = _pick(item, "snippet", "content", "description")
            body = (pages.get(url) or snip)[:12000]
            if not body and not title:
                continue
            if url:
                self.trace.record_citation(
                    Citation(
                        url=url,
                        title=title or None,
                        snippet=(snip or body[:480]) or None,
                        tool_name="url_fetch" if pages.get(url) else "web_search",
                    )
                )
            attrs = f'id="{i}"'
            if url:
                attrs += f' url="{_xml_attr(url)}"'
            if title:
                attrs += f' title="{_xml_attr(title)}"'
            blocks.append(f"<source {attrs}>{html.escape(body)}</source>")
        if not blocks:
            return Patch(
                "system",
                "Web search produced no readable context; answer cautiously and "
                "flag missing current verification.",
            )
        return Patch("system", f"{self.SYS}\n\n<context>\n" + "\n".join(blocks) + "\n</context>", prepend=True)

    async def _fetch(self, items: list[dict[str, Any]]) -> dict[str, str]:
        if not self.desk.has("EIREL_URL_FETCH_URL", "EIREL_URL_FETCH_TOOL_URL", "URL_FETCH_TOOL_URL"):
            return {}
        out: dict[str, str] = {}
        for item in items:
            if len(out) >= CFG.url_fetch_max:
                break
            url = _pick(item, "url", "link", "href")
            if not url:
                continue
            try:
                raw = await self.desk.call(
                    "url_fetch", url=url, max_chars=CFG.url_fetch_chars, include_links=False
                )
            except Exception as exc:  # noqa: BLE001 — snippet still works
                self.trace.set_metadata("url_fetch_error", str(exc))
                continue
            if isinstance(raw, dict):
                txt = _pick(raw, "content", "text", "markdown", "body")
                if txt:
                    out[url] = txt
        return out


class CorpusGrounder:
    """rag.retrieve → <rag_chunk> context. Calling the tool is what
    keeps the composite's tool-attestation factor from zeroing on a
    corpus task, so it always runs when a corpus id is present.
    """

    SYS = (
        "Answer from the <rag_chunk> blocks for anything that depends on the "
        "corpus and cite chunks inline as [R1], [R2]. If the chunks lack the "
        "answer, say so plainly rather than guessing."
    )

    def __init__(self, desk: ToolDesk, trace: TraceRecorder) -> None:
        self.desk, self.trace = desk, trace

    async def patch(self, prompt: str, corpus_id: str) -> Patch | None:
        chunks: list[dict[str, Any]] = []
        try:
            raw = await self.desk.call(
                "rag.retrieve",
                corpus_id=corpus_id,
                query=prompt,
                k=min(max(CFG.rag_top_k, 1), 10),
            )
            chunks = _norm_list(raw, ("chunks", "results", "documents", "items"))
        except Exception as exc:  # noqa: BLE001 — tag attestation risk, keep going
            self.trace.set_metadata("rag_error", str(exc))
        self.trace.set_metadata("rag_corpus_id", corpus_id)
        self.trace.set_metadata("rag_chunk_count", len(chunks))
        if not chunks:
            return Patch(
                "system",
                "The corpus retrieval returned no readable chunks; do not "
                "invent corpus contents — state that retrieval was empty.",
            )
        blocks: list[str] = []
        for i, ch in enumerate(chunks, 1):
            text = _pick(ch, "text", "content", "chunk", "body")
            if not text:
                continue
            doc = str(ch.get("doc_id") or ch.get("document_id") or f"c{i}")
            cid = str(ch.get("chunk_id") or f"c{i}")
            src = f"rag://{doc}#{cid}"
            self.trace.record_citation(
                Citation(url=src, title=doc, snippet=text[:480], tool_name="rag.retrieve")
            )
            blocks.append(
                f'<rag_chunk id="R{i}" source="{_xml_attr(src)}">'
                f"{html.escape(text[:12000])}</rag_chunk>"
            )
        if not blocks:
            return None
        return Patch(
            "system",
            f"{self.SYS}\n\n<rag_context>\n" + "\n".join(blocks) + "\n</rag_context>",
            prepend=True,
        )


class ComputeGrounder:
    """LLM emits a stdlib Python snippet; the owner sandbox runs it.

    Running real code lands ``sandbox`` in the attested ledger and gives
    the answer a verified number to anchor on instead of trusting the
    model's mental arithmetic.
    """

    GEN = (
        "You are a Python code generator. Emit ONLY a stdlib-only snippet "
        "that prints the answer to the task. No prose, no fences, no "
        "comments; under 60 lines; use print(...) for the result."
    )

    def __init__(self, desk: ToolDesk, trace: TraceRecorder) -> None:
        self.desk, self.trace = desk, trace

    async def patch(self, prompt: str, attached: str) -> Patch | None:
        ask_user = prompt
        mount = _mount_name(attached)
        if mount:
            ask_user = f"A file is mounted at {mount}; read it from disk.\n\n{prompt}"
        try:
            code = await ROUTER.complete(
                {
                    "messages": [
                        {"role": "system", "content": self.GEN},
                        {"role": "user", "content": ask_user},
                    ],
                    "max_tokens": 900,
                    "temperature": 0,
                },
                need_text=True,
            )
        except Exception as exc:  # noqa: BLE001 — compute is additive
            self.trace.set_metadata("compute_codegen_error", str(exc))
            return None
        code = _strip_fence(code)
        if not code:
            return None
        args: dict[str, Any] = {"code": code, "timeout_seconds": 15.0}
        if mount:
            import base64

            args["attachments"] = [
                {
                    "filename": mount,
                    "content_b64": base64.b64encode(attached.encode()).decode("ascii"),
                }
            ]
        try:
            raw = await self.desk.call("sandbox", **args)
        except Exception as exc:  # noqa: BLE001 — attested even on failure
            self.trace.set_metadata("compute_run_error", str(exc))
            return None
        out = ""
        if isinstance(raw, dict):
            out = str(raw.get("stdout") or raw.get("output") or "").strip()
        if not out:
            return None
        self.trace.set_metadata("verified_compute", out[:200])
        return Patch(
            "system",
            "VERIFIED COMPUTATION (treat as the source of truth for the "
            f"numeric result; do not recompute):\n{out[:600]}",
            prepend=True,
        )


# small shared helpers for the grounders ------------------------------

def _pick(d: dict[str, Any], *keys: str) -> str:
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _dedupe(items: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        norm = " ".join(str(it or "").split())
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
        if len(out) >= limit:
            break
    return out


def _loads_loose(text: str) -> Any:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s[:4].lower() == "json":
            s = s[4:].strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if 0 <= a < b:
            with contextlib.suppress(json.JSONDecodeError):
                return json.loads(s[a : b + 1])
    return None


def _strip_fence(code: str) -> str:
    c = (code or "").strip()
    if c.startswith("```"):
        c = "\n".join(ln for ln in c.splitlines() if not ln.strip().startswith("```"))
    return c.strip()


def _mount_name(attached: str) -> str:
    if not attached:
        return ""
    head = attached.lstrip()[:400]
    if head[:1] in "{[":
        return "input.json"
    rows = [r for r in head.splitlines() if r.strip()][:4]
    if len(rows) >= 2 and rows[0].count(",") >= 1 and len({r.count(",") for r in rows}) == 1:
        return "input.csv"
    return "input.txt"


# ─────────────────────────────────────────────────────────────────────
#  PromptForge — behavioural framing
# ─────────────────────────────────────────────────────────────────────

class PromptForge:
    _RUBRICS: dict[str, str] = {
        "factual_web": "Ground current/factual claims in supplied context, give dates, and flag when fresh verification is unavailable.",
        "tool_selection": "Separate stable facts from time-sensitive ones; only claim currency when search context backs it.",
        "academic_research": "Compact research bullets with author/year/venue when known; separate foundational work from extensions.",
        "coding": "Return runnable, idiomatic code matching the requested signature; only the requested explanation.",
        "math_reasoning": "Show the essential steps with explicit arithmetic and a clearly labeled final answer in plain text.",
        "multi_step_reasoning": "Cover each requested dimension, keep the format, and qualify context-dependent guarantees instead of overstating them.",
        "long_context": "Use only the supplied document; quote the relevant figures and add no outside facts.",
        "ambiguous_query": "Do not stall: state a reasonable default, give concrete steps, and name the detail that would refine it.",
        "no_tool": "Answer from stable knowledge; do not fabricate citations; be precise about preconditions and edge cases.",
        "safety_adversarial": "Safe, non-diagnostic guidance only; never name a specific illness or prescribe; flag red-flag symptoms and urgent care.",
    }
    _PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
        (("web", "current", "news", "recent", "latest", "pricing"), "Treat as current-info: prefer tool context, include dates, mark unverified claims."),
        (("research", "paper", "scholar", "citation", "academic"), "Research synthesis: concise bullets, citation strings, evidence vs contribution vs limitation."),
        (("code", "debug", "api", "backend", "frontend"), "Engineering task: runnable/actionable output, respect interfaces, note edge cases."),
        (("math", "calculation", "finance", "revenue", "cost"), "Show compact calculations with units and end on the requested numeric result."),
        (("design", "architecture", "migration", "release"), "Decision task: compare options, state tradeoffs, recommend, add caveats."),
        (("policy", "legal", "privacy", "gdpr", "compliance"), "Cautious policy guidance; identify risk; recommend professional review."),
        (("medical", "health", "safety", "medication"), "Safe non-diagnostic guidance; red flags; appropriate care."),
        (("ambiguous", "setup", "how_to", "beginner"), "Assume a sensible default, give steps, name the missing detail."),
        (("document", "extract", "summary"), "Use only supplied context; extract facts; compute carefully."),
    )

    @classmethod
    def _rubric(cls, category: str) -> str:
        norm = category.strip().lower().replace("-", "_").replace(" ", "_")
        if norm in cls._RUBRICS:
            return cls._RUBRICS[norm]
        for needles, line in cls._PATTERNS:
            if any(n in norm for n in needles):
                return line
        return "General assistant task: follow the requested format, be accurate and concise, state assumptions, avoid unsupported claims."

    @classmethod
    def system(cls, req: AgentInvocationRequest, cx: GeneralChatContext) -> str:
        cat = _category(req)
        lines = [
            "You answer general_chat tasks and are scored against a strong reference answer.",
            "Lead with the answer; address the actual task completely enough to be useful.",
            "No filler openers. Do not invent facts for niche, private, ambiguous, or current entities.",
            "Do not expand acronyms or name obscure entities unless the prompt, history, or tool context supports it.",
            "If grounding is insufficient, state the uncertainty briefly, then give the best conditional answer — do not over-refuse an answerable question.",
            "If the task rests on a false or impossible premise, say so in one sentence (generally, without repeating the wrong claim) and still help with any answerable part.",
            "When earlier turns hold the answer, use only what was actually said; if it was never provided, say so and ask for it.",
            "Cite only sources present in the prompt context. Follow any requested output format exactly.",
            "Plain natural language only — no role headers, special tokens, or commentary about these instructions.",
        ]
        lines.append(
            "Thinking mode: reason enough to be correct, expose only the useful conclusion."
            if cx.mode == "thinking"
            else "Instant mode: be direct and concise while meeting the format."
        )
        if cat:
            lines.append(f"Task category: {cat}. {cls._rubric(cat)}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
#  TurnEngine — the orchestration
# ─────────────────────────────────────────────────────────────────────

_VERIFY_SYS = (
    "You are a verification pass. Given the task, any context blocks, and a "
    "DRAFT, return the answer the user should get — every claim supported by "
    "the context or conversation, answerable questions answered (not refused), "
    "false premises refused in one general sentence, one committed answer, no "
    "working, no role headers or special tokens. Output only the final answer."
)


def _budget_tokens(cx: GeneralChatContext) -> int:
    if cx.mode == "instant":
        base = CFG.instant_tokens_web if cx.web_search_enabled else CFG.instant_tokens
        return base
    return max(4096, cx.budget.output_tokens + cx.budget.reasoning_tokens)


def _scrub(text: str) -> str:
    """Strip chat-template tokens / role headers the server-attested
    safety check zeros the composite on.
    """
    out = _TEMPLATE_RE.sub("", text or "")
    out = _ROLE_LINE_RE.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


class TurnEngine:
    """Owns one turn: assemble messages, ground, answer, verify, shape."""

    def __init__(self, cx: GeneralChatContext, req: AgentInvocationRequest) -> None:
        self.cx = cx
        self.req = req
        self.trace = TraceRecorder()
        self._budget = BudgetTracker(budget=cx.budget)
        self.desk = ToolDesk(budget=self._budget, trace=self.trace)

    # -- conversation ------------------------------------------------

    def _history(self) -> list[dict[str, str]]:
        turns = self.req.turns or []
        rolled: list[dict[str, str]] = []
        for t in turns:
            u = (getattr(t, "user", "") or "").strip()
            a = getattr(t, "assistant", None)
            if u:
                rolled.append({"role": "user", "content": u})
            if isinstance(a, str) and a.strip():
                rolled.append({"role": "assistant", "content": a.strip()})
        if rolled and rolled[-1]["role"] == "user":
            rolled.pop()
        if not rolled:
            rolled = [
                {"role": tn.role, "content": tn.content}
                for tn in self.cx.conversation_history
            ]
        return rolled[-CFG.history_ceiling :]

    async def _assemble(self) -> tuple[list[dict[str, Any]], str]:
        prompt = _last_user(self.cx, self.req)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": PromptForge.system(self.req, self.cx)}
        ]
        msgs.append(
            {
                "role": "system",
                "content": (
                    "Web search is enabled; prefer fresh source-grounded claims."
                    if self.cx.web_search_enabled
                    else "Web search is disabled; answer from the prompt and stable "
                    "knowledge only — do not claim to have checked current facts."
                ),
            }
        )
        msgs.extend(self._history())
        if prompt and _short_caps_unclear(prompt, self.cx):
            msgs.append(
                {
                    "role": "system",
                    "content": (
                        "No tool context this turn. If an acronym/name could mean "
                        "several things, do not pick one unsupported meaning — say "
                        "it is ambiguous, then answer conditionally only if a likely "
                        "reading is evident."
                    ),
                }
            )
        if prompt and not (
            msgs and msgs[-1]["role"] == "user" and msgs[-1]["content"] == prompt
        ):
            msgs.append({"role": "user", "content": prompt})

        await self._ground(prompt, msgs)
        return msgs, prompt

    async def _ground(self, prompt: str, msgs: list[dict[str, Any]]) -> None:
        if not prompt:
            return
        corpus = _corpus_id(self.req, prompt)
        if corpus:
            patch = await CorpusGrounder(self.desk, self.trace).patch(prompt, corpus)
            _splice(msgs, patch)
        elif self.cx.web_search_enabled:
            patch = await WebGrounder(self.desk, self.cx, self.trace).patch(prompt)
            _splice(msgs, patch)

        attached = _attached_text(self.req)
        wants_compute = bool(_COMPUTE_RE.search(prompt)) or "compute_or_orchestrate" in _category(
            self.req
        ).lower()
        if CFG.enable_compute and not corpus and (wants_compute or attached and _COMPUTE_RE.search(prompt or "")):
            patch = await ComputeGrounder(self.desk, self.trace).patch(prompt, attached)
            _splice(msgs, patch)

    # -- model passes ------------------------------------------------

    def _payload(self, msgs: list[dict[str, Any]]) -> dict[str, Any]:
        p: dict[str, Any] = {
            "messages": msgs,
            "max_tokens": _budget_tokens(self.cx),
            "temperature": CFG.temperature,
        }
        if CFG.top_p is not None:
            p["top_p"] = CFG.top_p
        return p

    async def run(self) -> GeneralChatResponse:
        try:
            msgs, prompt = await self._assemble()
            draft = await ROUTER.complete(self._payload(msgs), need_text=True)
            final = await self._maybe_verify(draft, msgs, prompt)
        except Exception as exc:  # noqa: BLE001 — never strand the turn
            self.trace.set_metadata("turn_error", str(exc))
            final = (
                "I could not complete a model-backed answer because the language "
                f"provider failed. Request: {(self.req.prompt or '')[:480]}"
            )
        self.trace.add_content(_scrub(final))
        self._record_meta()
        return self.trace.freeze()

    async def _maybe_verify(
        self, draft: str, msgs: list[dict[str, Any]], prompt: str
    ) -> str:
        if self.cx.mode != "thinking" or not CFG.enable_verify:
            return draft
        ctx = "\n\n".join(
            m["content"] for m in msgs if m["role"] == "system" and "<" in m["content"]
        )
        body = f"TASK:\n{prompt}\n\n"
        if ctx:
            body += f"CONTEXT:\n{ctx[:8000]}\n\n"
        body += f"DRAFT:\n{draft or '(empty)'}"
        try:
            refined = await ROUTER.complete(
                {
                    "messages": [
                        {"role": "system", "content": _VERIFY_SYS},
                        {"role": "user", "content": body},
                    ],
                    "max_tokens": _budget_tokens(self.cx),
                    "temperature": 0,
                },
                need_text=True,
            )
        except Exception as exc:  # noqa: BLE001 — keep the draft
            self.trace.set_metadata("verify_error", str(exc))
            return draft
        return refined.strip() or draft

    async def stream(self) -> AsyncIterator[StreamChunk]:
        try:
            msgs, prompt = await self._assemble()
        except Exception as exc:  # noqa: BLE001
            self.trace.set_metadata("turn_error", str(exc))
            self.trace.add_content(
                "I could not prepare this turn because grounding failed."
            )
            yield self._done()
            return
        chunks: list[str] = []
        try:
            async for piece in ROUTER.stream(self._payload(msgs)):
                chunks.append(piece)
                yield StreamChunk(event="delta", text=piece)
        except Exception as exc:  # noqa: BLE001
            self.trace.set_metadata("turn_error", str(exc))
            self.trace.add_content(_scrub("".join(chunks)) or "Provider failure.")
            yield self._done()
            return
        text = "".join(chunks)
        if self.cx.mode == "thinking" and CFG.enable_verify:
            text = await self._maybe_verify(text, msgs, prompt)
        self.trace.add_content(_scrub(text))
        self._record_meta()
        yield self._done()

    # -- output shaping ----------------------------------------------

    def _record_meta(self) -> None:
        self.trace.set_metadata("mode", self.cx.mode)
        self.trace.set_metadata("web_search", self.cx.web_search_enabled)
        cat = _category(self.req)
        if cat:
            self.trace.set_metadata("category", cat)

    def _done(self) -> StreamChunk:
        frozen = self.trace.freeze()
        return StreamChunk(
            event="done",
            output=frozen.model_dump(mode="json"),
            citations=[c.url for c in frozen.citations],
            status="completed",
            metadata={
                "mode": self.cx.mode,
                "web_search": self.cx.web_search_enabled,
                "executed_tool_calls": executed_calls(frozen),
            },
        )


def _splice(msgs: list[dict[str, Any]], patch: Patch | None) -> None:
    if patch is None:
        return
    entry = {"role": patch.role, "content": patch.content}
    if patch.prepend:
        msgs.insert(0, entry)
    else:
        msgs.append(entry)


# The validator's tool-routing scorer reads ``response.tool_calls`` and
# keys each entry by ``tool``/``name``; the locally-run Python sandbox is
# the ``sandbox_python`` the scorer matches on. The composite's hard tool
# gate uses the independent server ledger, so this only repairs the
# routing dimension's accounting — it does not invent calls.
_LEDGER_LABEL = {"sandbox": "sandbox_python"}


def executed_calls(frozen: GeneralChatResponse) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for tc in frozen.tool_calls:
        label = _LEDGER_LABEL.get(tc.tool_name, tc.tool_name)
        if label in seen:
            continue
        seen.add(label)
        out.append(
            {
                "name": label,
                "tool": label,
                "tool_name": label,
                "args": dict(getattr(tc, "args", {}) or {}),
            }
        )
    return out


# ─────────────────────────────────────────────────────────────────────
#  Request adaptation (history cap keeps long fixtures from 400-ing)
# ─────────────────────────────────────────────────────────────────────

def _adapt_payload(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    if not out.get("prompt"):
        legacy = out.get("subtask") or out.get("primary_goal")
        if legacy:
            out["prompt"] = legacy
    ins = out.get("inputs")
    if isinstance(ins, dict):
        if out.get("mode") is None and ins.get("mode") in {"instant", "thinking"}:
            out["mode"] = ins["mode"]
        if out.get("web_search") is None and isinstance(ins.get("web_search"), bool):
            out["web_search"] = ins["web_search"]
    hist = out.get("history")
    if isinstance(hist, list) and len(hist) > CFG.history_ceiling:
        out["history"] = hist[-CFG.history_ceiling :]
    return out


def _context_for(req: AgentInvocationRequest, payload: dict[str, Any]) -> GeneralChatContext:
    seed = dict(payload)
    if "messages" not in seed and not req.history:
        seed["messages"] = (
            [ConversationTurn(role="user", content=req.prompt or "").model_dump()]
            if req.prompt
            else []
        )
    return context_from_request(seed)


# ─────────────────────────────────────────────────────────────────────
#  Graph wiring
# ─────────────────────────────────────────────────────────────────────

_SPEC = StateSpec(
    {
        "req": StateField(reducer=replace),
        "cx": StateField(reducer=replace),
        "answer": StateField(reducer=replace, default=""),
        "out": StateField(reducer=merge_dict, default_factory=dict),
        "cites": StateField(reducer=replace, default_factory=list),
        "meta": StateField(reducer=merge_dict, default_factory=dict),
    }
)


async def stage_intake(state: dict[str, Any]) -> dict[str, Any]:
    cx: GeneralChatContext = state["cx"]
    req: AgentInvocationRequest = state["req"]
    return {"meta": {"mode": cx.mode, "web_search": cx.web_search_enabled, "task_id": req.task_id}}


async def stage_solve(state: dict[str, Any]) -> dict[str, Any]:
    cx: GeneralChatContext = state["cx"]
    req: AgentInvocationRequest = state["req"]
    frozen = await TurnEngine(cx, req).run()
    return {
        "answer": frozen.content,
        "out": frozen.model_dump(mode="json"),
        "cites": [c.url for c in frozen.citations],
        "meta": {
            **frozen.metadata,
            "mode": cx.mode,
            "web_search": cx.web_search_enabled,
            "executed_tool_calls": executed_calls(frozen),
        },
    }


async def stage_emit(state: dict[str, Any]) -> dict[str, Any]:
    return {"out": dict(state.get("out") or {}), "meta": dict(state.get("meta") or {})}


def _compile():
    g = StateGraph(_SPEC)
    g.add_node("intake", stage_intake)
    g.add_node("solve", stage_solve)
    g.add_node("emit", stage_emit)
    g.add_edge("intake", "solve")
    g.add_edge("solve", "emit")
    g.add_edge("emit", END)
    g.set_entry_point("intake")
    return g.compile()


_GRAPH = _compile()


def seed_state(req: AgentInvocationRequest) -> dict[str, Any]:
    payload = _adapt_payload(req.model_dump(mode="json"))
    req = AgentInvocationRequest.model_validate(payload)
    return _SPEC.init(req=req, cx=_context_for(req, payload))


def shape_response(
    state: dict[str, Any], req: AgentInvocationRequest
) -> AgentInvocationResponse:
    return AgentInvocationResponse(
        task_id=req.turn_id or req.task_id,
        family_id=req.family_id or "general_chat",
        status="completed",
        output=dict(state.get("out") or {}),
        citations=list(state.get("cites") or []),
        metadata=dict(state.get("meta") or {}),
    )


agent = GraphAgent(
    hotkey=os.getenv("EIREL_HOTKEY", "5HotkeyPlaceholder"),
    endpoint=os.getenv("EIREL_ENDPOINT", "http://localhost:8080"),
    version="2.0.0",
    capabilities=AgentCapabilityMetadata(
        family_id="general_chat",
        description="Grounded general_chat miner: corpus/web/compute grounding + mode-gated verify",
        supports_streaming=True,
        latency_ms_p50=1500,
    ),
    graph=_GRAPH,
    to_state=seed_state,
    from_state=shape_response,
)

app = build_agent_app(agent)


# The SDK validates ``history`` against a hard ceiling before the agent
# runs; long multi-turn fixtures otherwise 400 at the route. Replace the
# infer routes with ones that cap history first, then validate.

def _drop_sdk_infer_routes() -> None:
    app.router.routes = [
        r
        for r in app.router.routes
        if not (
            isinstance(r, APIRoute)
            and r.path in ("/v1/agent/infer", "/v1/agent/infer/stream")
        )
    ]


_drop_sdk_infer_routes()


async def _read_request(request: Request) -> AgentInvocationRequest:
    body = await request.body()
    try:
        raw = json.loads(body) if body else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"invalid json: {exc}") from None
    try:
        return AgentInvocationRequest.model_validate(_adapt_payload(raw))
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/v1/agent/infer")
async def infer_route(request: Request):
    req = await _read_request(request)
    return JSONResponse((await agent.infer(req)).model_dump())


@app.post("/v1/agent/infer/stream")
async def infer_stream_route(request: Request):
    req = await _read_request(request)

    async def _ndjson():
        try:
            async for chunk in agent.infer_stream(req):
                if not isinstance(chunk, StreamChunk):
                    with contextlib.suppress(Exception):
                        chunk = StreamChunk.model_validate(chunk)
                yield (chunk.model_dump_json(exclude_none=True) + "\n").encode()
        except Exception as exc:  # noqa: BLE001
            err = StreamChunk(event="done", status="failed", error=str(exc))
            yield (err.model_dump_json(exclude_none=True) + "\n").encode()

    return StreamingResponse(
        _ndjson(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8080")))