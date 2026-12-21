"""Offline unit and integration tests for web_search and web_fetch LangChain tools."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph

from agent.config import Settings, load_settings
from agent.graph import AgentState, _build_tool_node
from agent.permissions import RiskLevel
from agent.tools import build_default_tools, get_tool_risk_levels
from agent.tools.web import (
    extract_readable_text,
    make_web_fetch_tool,
    make_web_search_tool,
    validate_public_url,
)


def _fake_resolver(mapping: dict[str, list[str]]) -> Any:
    """Build a fake ``socket.getaddrinfo`` resolver returning the mapped IP strings."""

    def resolve(host: str, port: int, type: int = 0) -> list[Any]:
        if host not in mapping:
            raise socket.gaierror(f"Name or service not known: {host}")
        results: list[Any] = []
        for ip in mapping[host]:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
            results.append((family, socket.SOCK_STREAM, 0, "", sockaddr))
        return results

    return resolve


def test_web_search_formats_results_and_forwards_args() -> None:
    """web_search formats numbered results and forwards optional filters."""
    captured: list[tuple[str, int, str | None, str | None]] = []

    def fake_search(
        query: str, max_results: int, timelimit: str | None, region: str | None
    ) -> list[dict[str, Any]]:
        captured.append((query, max_results, timelimit, region))
        return [
            {
                "title": "Python Docs",
                "href": "https://docs.python.org/3/",
                "body": "Official Python 3 documentation.",
            },
            {
                "title": "PEPs",
                "href": "https://peps.python.org/",
                "body": "Python Enhancement Proposals.",
            },
        ]

    tool = make_web_search_tool(search_fn=fake_search)
    assert get_tool_risk_levels([tool])["web_search"] == RiskLevel.READ
    schema = convert_to_openai_tool(tool)
    assert schema["function"]["name"] == "web_search"

    result = tool.invoke(
        {
            "query": "python docs",
            "max_results": 2,
            "timelimit": "m",
            "region": "us-en",
        }
    )

    assert captured == [("python docs", 2, "m", "us-en")]
    assert "1. Python Docs" in result
    assert "URL: https://docs.python.org/3/" in result
    assert "Snippet: Official Python 3 documentation." in result
    assert "2. PEPs" in result


def test_web_search_empty_query_empty_results_and_errors() -> None:
    """web_search handles blank queries, empty results, and backend errors cleanly."""
    called = False

    def boom(
        query: str, max_results: int, timelimit: str | None, region: str | None
    ) -> list[dict[str, Any]]:
        nonlocal called
        called = True
        raise RuntimeError("rate limited")

    err_tool = make_web_search_tool(search_fn=boom)
    assert err_tool.invoke({"query": "   "}).startswith("Error:")
    assert called is False

    error_result = err_tool.invoke({"query": "test"})
    assert error_result.startswith("Error:")
    assert "rate limited" in error_result

    empty_tool = make_web_search_tool(search_fn=lambda *_: [])
    assert empty_tool.invoke({"query": "obscure"}) == "No search results found."


def test_web_search_default_maps_ddgs_no_results_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DDGSException('No results found.') maps cleanly to 'No search results found.'."""
    from ddgs.exceptions import DDGSException

    class _FakeDDGS:
        def __init__(self, timeout: int | None = None) -> None:
            self.timeout = timeout

        def __enter__(self) -> _FakeDDGS:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
            raise DDGSException("No results found.")

    monkeypatch.setattr("ddgs.DDGS", _FakeDDGS)
    result = make_web_search_tool(timeout=10).invoke({"query": "nothing-matches"})
    assert result == "No search results found."


def test_validate_public_url_allows_public_http_and_https() -> None:
    """Public HTTP and HTTPS URLs pass SSRF validation."""
    resolver = _fake_resolver({"example.com": ["93.184.216.34"]})
    assert validate_public_url("https://example.com/path", resolver=resolver) == (
        "https://example.com/path"
    )
    assert validate_public_url("http://example.com:8080/", resolver=resolver) == (
        "http://example.com:8080/"
    )
    assert validate_public_url("https://93.184.216.34/", resolver=resolver) == (
        "https://93.184.216.34/"
    )


@pytest.mark.parametrize(
    "url",
    [
        "",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "data:text/plain,hello",
        "https://user:pass@example.com/",
        "https://example.com/\nheader",
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://localhost/",
        "http://sub.localhost/",
        "https://example.com:99999/",
    ],
)
def test_validate_public_url_blocks_unsafe_urls(url: str) -> None:
    """Non-HTTP schemes, credentials, and non-public hosts/IPs are rejected."""
    resolver = _fake_resolver({"example.com": ["93.184.216.34"]})
    with pytest.raises(ValueError):
        validate_public_url(url, resolver=resolver)


def test_validate_public_url_blocks_private_mixed_and_unresolvable_dns() -> None:
    """DNS entries resolving to private/mixed IPs or failing resolution are blocked."""
    resolver = _fake_resolver(
        {
            "internal.test": ["127.0.0.1"],
            "mixed.test": ["93.184.216.34", "10.0.0.5"],
        }
    )
    with pytest.raises(ValueError, match="non-public"):
        validate_public_url("https://internal.test/", resolver=resolver)
    with pytest.raises(ValueError, match="non-public"):
        validate_public_url("https://mixed.test/", resolver=resolver)
    with pytest.raises(ValueError, match="Could not resolve"):
        validate_public_url("https://missing.test/", resolver=resolver)


def test_extract_readable_text_html_plain_json_and_binary_rejection() -> None:
    """HTML extractor strips scripts/styles/svg/template and rejects binary types."""
    html = (
        b"<html><head><title>Hello   World</title>"
        b"<style>.x{color:red}</style>"
        b"<script>alert('bad')</script></head>"
        b"<body><h1>Heading</h1><p>First   paragraph.</p>"
        b"<noscript>No JS</noscript><svg><text>SVG</text></svg>"
        b"<template><p>Hidden</p></template>"
        b"<script/><div>Second line</div></body></html>"
    )

    title, text = extract_readable_text(html, "text/html; charset=utf-8")
    assert title == "Hello World"
    assert "Heading" in text
    assert "First paragraph." in text
    assert "Second line" in text
    for forbidden in ("alert", "color:red", "No JS", "SVG", "Hidden"):
        assert forbidden not in text

    _, plain = extract_readable_text(b"  plain text  ", "text/plain")
    assert plain == "plain text"

    _, js = extract_readable_text(b'{"ok": true}', "application/json")
    assert js == '{"ok": true}'

    for mime in ("application/pdf", "image/png", "application/octet-stream", ""):
        with pytest.raises(ValueError, match="Unsupported content type"):
            extract_readable_text(b"bytes", mime)


def test_web_fetch_html_and_max_chars() -> None:
    """web_fetch extracts readable HTML text and honors optional max_chars."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = (
            "<html><head><title>Sample</title></head>"
            f"<body><p>{'alpha ' * 80}</p></body></html>"
        )
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=body)

    tool = make_web_fetch_tool(
        transport=httpx.MockTransport(handler),
        resolver=_fake_resolver({"example.com": ["93.184.216.34"]}),
    )
    assert get_tool_risk_levels([tool])["web_fetch"] == RiskLevel.READ

    full = tool.invoke({"url": "https://example.com/article"})
    assert "URL: https://example.com/article" in full
    assert "Title: Sample" in full
    assert "Status: 200" in full
    assert "alpha" in full

    capped = tool.invoke({"url": "https://example.com/article", "max_chars": 200})
    assert len(capped) <= 200
    assert "[... truncated " in capped


def test_web_fetch_follows_safe_redirects_and_blocks_ssrf_redirect() -> None:
    """Redirects are validated per hop, following public URLs and blocking private ones."""

    def safe_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/final"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="arrived")

    resolver = _fake_resolver({"example.com": ["93.184.216.34"]})
    ok_tool = make_web_fetch_tool(transport=httpx.MockTransport(safe_handler), resolver=resolver)
    ok_result = ok_tool.invoke({"url": "https://example.com/start"})
    assert "URL: https://example.com/final" in ok_result
    assert "arrived" in ok_result

    def ssrf_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith("https://example.com/"):
            return httpx.Response(
                302,
                headers={"location": "http://169.254.169.254/latest/meta-data/"},
            )
        raise AssertionError("SSRF target must never be requested!")

    ssrf_tool = make_web_fetch_tool(transport=httpx.MockTransport(ssrf_handler), resolver=resolver)
    blocked = ssrf_tool.invoke({"url": "https://example.com/redirect"})
    assert blocked.startswith("Error:")
    assert "non-public" in blocked.lower()

    def loop_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "/loop"})

    loop_tool = make_web_fetch_tool(
        max_redirects=2,
        transport=httpx.MockTransport(loop_handler),
        resolver=resolver,
    )
    loop_result = loop_tool.invoke({"url": "https://example.com/loop"})
    assert loop_result.startswith("Error:")
    assert "redirect" in loop_result.lower()


def test_web_fetch_byte_limit_http_errors_and_timeout() -> None:
    """web_fetch caps streamed bytes, rejects binary types, and reports errors cleanly."""
    resolver = _fake_resolver({"example.com": ["93.184.216.34"]})

    def big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"A" * 500)

    big_tool = make_web_fetch_tool(
        max_bytes=100,
        transport=httpx.MockTransport(big_handler),
        resolver=resolver,
    )
    big_result = big_tool.invoke({"url": "https://example.com/big"})
    assert "response truncated at byte limit" in big_result
    assert "A" * 101 not in big_result

    def bin_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")

    bin_tool = make_web_fetch_tool(transport=httpx.MockTransport(bin_handler), resolver=resolver)
    assert bin_tool.invoke({"url": "https://example.com/doc.pdf"}).startswith("Error:")

    def not_found_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, headers={"content-type": "text/plain"}, text="nope")

    nf_tool = make_web_fetch_tool(
        transport=httpx.MockTransport(not_found_handler),
        resolver=resolver,
    )
    nf_result = nf_tool.invoke({"url": "https://example.com/missing"})
    assert "404" in nf_result

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    to_tool = make_web_fetch_tool(
        timeout=5,
        transport=httpx.MockTransport(timeout_handler),
        resolver=resolver,
    )
    to_result = to_tool.invoke({"url": "https://example.com/slow"})
    assert to_result.startswith("Error:")
    assert "timed out" in to_result.lower()


def test_default_tools_and_config_include_web_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default toolset registers web_search and web_fetch as READ and respects WEB_TIMEOUT."""
    env_file = tmp_path / ".env"
    env_file.write_text("WEB_TIMEOUT=22\n", encoding="utf-8")
    monkeypatch.delenv("WEB_TIMEOUT", raising=False)
    settings = load_settings(env_file)
    assert settings.web_timeout == 22

    default_settings = Settings()
    assert default_settings.web_timeout == 15

    tools = build_default_tools(default_settings)
    risks = get_tool_risk_levels(tools)
    assert risks["web_search"] == RiskLevel.READ
    assert risks["web_fetch"] == RiskLevel.READ


def test_tool_node_truncates_oversized_web_fetch_output() -> None:
    """ToolNode applies 75%/25% truncation to large web_fetch responses."""

    def big_text_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text=("START " + ("x" * 2000) + " END"),
        )

    tool = make_web_fetch_tool(
        transport=httpx.MockTransport(big_text_handler),
        resolver=_fake_resolver({"example.com": ["93.184.216.34"]}),
    )
    node = _build_tool_node([tool], max_tool_output_chars=250)
    graph = (
        StateGraph(AgentState)
        .add_node("tools", node)
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
    )
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "wf1", "name": "web_fetch", "args": {"url": "https://example.com/long"}}
                ],
            )
        ],
        "denied_tool_call_ids": [],
    }
    output = graph.invoke(state)["messages"][-1].content
    assert "[... truncated " in output
    assert len(output) <= 250
    assert "START" in output
    assert "END" in output
