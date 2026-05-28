"""The owner-stamped job tag must always reach the validator.

The validator keys the server-attested tool ledger off
``done.metadata.proxy_cost_tag`` (never the miner-echoed ``job_id``), so
owner-api must stamp that tag even when the cost-proxy lookup fails — the
tool ledger lives in owner-api's own DB, independent of the cost proxy.
"""
from __future__ import annotations

import json

import httpx

from control_plane.owner_api.routers import runtime as rt


def _stub_async_client(monkeypatch, ndjson: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=ndjson)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    class StubAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(rt.httpx, "AsyncClient", StubAsyncClient)


async def _collect(gen) -> list[dict]:
    out = []
    async for chunk in gen:
        out.append(json.loads(chunk.decode("utf-8")))
    return out


async def test_proxy_cost_tag_stamped_even_when_cost_lookup_fails(monkeypatch):
    # Cost proxy unreachable → _fetch_proxy_cost returns None.
    async def _no_cost(job_id):
        return None

    monkeypatch.setattr(rt, "_fetch_proxy_cost", _no_cost)
    _stub_async_client(
        monkeypatch,
        b'{"event":"delta","text":"hi"}\n{"event":"done","status":"completed"}\n',
    )

    tag = "task-eval=t1;deployment=d1"
    frames = await _collect(
        rt._proxy_stream_lines_to_pod(
            pod_endpoint="http://pod.test",
            payload={"turn_id": "t1"},
            cost_tag=tag,
        )
    )

    done = frames[-1]
    assert done["event"] == "done"
    # The owner-stamped tag is present despite the failed cost lookup...
    assert done["metadata"]["proxy_cost_tag"] == tag
    # ...while the cost fields are omitted (no ledger data this time).
    assert "proxy_cost_usd" not in done["metadata"]


async def test_proxy_cost_fields_present_when_lookup_succeeds(monkeypatch):
    async def _cost(job_id):
        return {"llm_cost_usd": 0.01, "tool_cost_usd": 0.0, "absent": False}

    monkeypatch.setattr(rt, "_fetch_proxy_cost", _cost)
    _stub_async_client(monkeypatch, b'{"event":"done","status":"completed"}\n')

    tag = "task-eval=t2;deployment=d2"
    frames = await _collect(
        rt._proxy_stream_lines_to_pod(
            pod_endpoint="http://pod.test",
            payload={"turn_id": "t2"},
            cost_tag=tag,
        )
    )
    done = frames[-1]
    assert done["metadata"]["proxy_cost_tag"] == tag
    assert done["metadata"]["proxy_cost_usd"] == 0.01
