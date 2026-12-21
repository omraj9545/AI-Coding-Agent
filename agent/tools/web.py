"""Internet search (ddgs) and SSRF-guarded webpage fetching LangChain tools."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.parse import urljoin, urlsplit

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.permissions import RiskLevel
from agent.tools.base import truncate_output

DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_CAP = 10
DEFAULT_WEB_TIMEOUT = 15
DEFAULT_MAX_FETCH_BYTES = 1_000_000
DEFAULT_MAX_REDIRECTS = 5
DEFAULT_USER_AGENT = "ai-coding-agent/0.1"

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_ALLOWED_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "text/markdown",
        "application/json",
        "text/xml",
        "application/xml",
    }
)
_SKIP_HTML_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_BLOCK_HTML_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "tr",
        "pre",
        "blockquote",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "main",
    }
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_CHARSET_RE = re.compile(r"charset\s*=\s*['\"]?([^;'\"\s]+)", re.IGNORECASE)

SearchFn = Callable[[str, int, str | None, str | None], list[dict[str, Any]]]
ResolverFn = Callable[..., list[Any]]


def _is_public_ip(raw_ip: str) -> bool:
    """Return True only if ``raw_ip`` is a globally routable unicast address."""
    if "%" in raw_ip:
        return False
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_global and not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_url(url: str, resolver: ResolverFn = socket.getaddrinfo) -> str:
    """Validate that ``url`` is an HTTP(S) URL resolving strictly to public IPs."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL must not be empty.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in cleaned):
        raise ValueError("URL contains invalid control or whitespace characters.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Unsupported URL scheme '{scheme or '(none)'}'. Only http and https are allowed."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs with embedded credentials are not allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL must include a hostname.")

    normalized_host = hostname.lower().rstrip(".")
    if normalized_host == "localhost" or normalized_host.endswith(".localhost"):
        raise ValueError(f"Blocked loopback host '{hostname}'.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid URL port: {exc}") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    elif not (1 <= port <= 65535):
        raise ValueError(f"Invalid URL port: {port}")

    # Check literal IP addresses directly before invoking DNS resolution.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if not _is_public_ip(hostname):
            raise ValueError(f"Blocked non-public IP address: {hostname}")
        return cleaned

    try:
        infos = resolver(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not infos:
        raise ValueError(f"Hostname '{hostname}' did not resolve to any IP address.")

    for entry in infos:
        sockaddr = entry[4]
        ip_str = str(sockaddr[0])
        if not _is_public_ip(ip_str):
            raise ValueError(f"Blocked non-public IP address ({ip_str}) for host '{hostname}'.")

    return cleaned


def _parse_mime_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def _extract_charset(content_type: str) -> str | None:
    match = _CHARSET_RE.search(content_type)
    return match.group(1) if match else None


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor skipping scripts and non-text elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if lower == "title":
            self._in_title = True
            return
        if lower in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skip_depth and tag.lower() in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIP_HTML_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if lower == "title":
            self._in_title = False
            return
        if lower in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        self._parts.append(data)

    def get_title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._title_parts)).strip()

    def get_text(self) -> str:
        raw = "".join(self._parts).replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in raw.split("\n")]
        normalized = "\n".join(lines)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()


def extract_readable_text(
    body: bytes,
    content_type: str,
    charset: str | None = None,
) -> tuple[str, str]:
    """Decode response bytes and extract ``(title, text)`` for allowlisted text types."""
    mime = _parse_mime_type(content_type)
    if mime not in _ALLOWED_CONTENT_TYPES:
        raise ValueError(f"Unsupported content type: {mime or 'unknown'}")

    encoding = charset or _extract_charset(content_type) or "utf-8"
    try:
        decoded = body.decode(encoding, errors="replace")
    except LookupError:
        decoded = body.decode("utf-8", errors="replace")

    if mime in {"text/html", "application/xhtml+xml"}:
        parser = _ReadableHTMLParser()
        parser.feed(decoded)
        parser.close()
        return parser.get_title(), parser.get_text()

    return "", decoded.strip()


class WebSearchArgs(BaseModel):
    """Arguments for searching the public internet."""

    query: str = Field(description="Search query to run on the web.")
    max_results: int = Field(
        default=DEFAULT_MAX_RESULTS,
        ge=1,
        le=MAX_RESULTS_CAP,
        description="Maximum number of search results to return (1-10).",
    )
    timelimit: Literal["d", "w", "m", "y"] | None = Field(
        default=None,
        description="Optional recency filter: d (day), w (week), m (month), or y (year).",
    )
    region: str | None = Field(
        default=None,
        description="Optional region code such as 'us-en' or 'wt-wt'.",
    )


class WebFetchArgs(BaseModel):
    """Arguments for fetching a public webpage."""

    url: str = Field(description="Public HTTP or HTTPS URL to fetch.")
    max_chars: int | None = Field(
        default=None,
        ge=100,
        description="Optional character cap for returned text (also bounded by global limit).",
    )


def make_web_search_tool(
    timeout: int = DEFAULT_WEB_TIMEOUT,
    search_fn: SearchFn | None = None,
) -> StructuredTool:
    """Create the zero-key ``web_search`` LangChain tool backed by ``ddgs``."""

    def _default_search(
        query: str,
        max_results: int,
        timelimit: str | None,
        region: str | None,
    ) -> list[dict[str, Any]]:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        kwargs: dict[str, Any] = {"max_results": max_results}
        if timelimit is not None:
            kwargs["timelimit"] = timelimit
        if region is not None:
            kwargs["region"] = region
        try:
            with DDGS(timeout=timeout) as client:
                results = client.text(query, **kwargs)
        except DDGSException as exc:
            if str(exc).strip().lower() == "no results found.":
                return []
            raise
        return list(results) if results is not None else []

    def web_search(
        query: str,
        max_results: int = DEFAULT_MAX_RESULTS,
        timelimit: Literal["d", "w", "m", "y"] | None = None,
        region: str | None = None,
    ) -> str:
        cleaned_query = query.strip()
        if not cleaned_query:
            return "Error: query must not be empty."

        runner = search_fn if search_fn is not None else _default_search
        try:
            results = runner(cleaned_query, max_results, timelimit, region)
        except Exception as exc:
            return f"Error: Web search failed: {exc}"

        if not results:
            return "No search results found."

        blocks: list[str] = []
        for idx, item in enumerate(results, start=1):
            title = str(item.get("title") or "(untitled)").strip()
            url = str(item.get("href") or item.get("url") or "").strip()
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            lines = [f"{idx}. {title}"]
            if url:
                lines.append(f"   URL: {url}")
            if snippet:
                lines.append(f"   Snippet: {snippet}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    return StructuredTool.from_function(
        func=web_search,
        name="web_search",
        description=(
            "Search the public internet for current information, returning titles, URLs, "
            "and snippets."
        ),
        args_schema=WebSearchArgs,
        metadata={"risk_level": RiskLevel.READ},
    )


def make_web_fetch_tool(
    timeout: int = DEFAULT_WEB_TIMEOUT,
    max_bytes: int = DEFAULT_MAX_FETCH_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    transport: httpx.BaseTransport | None = None,
    resolver: ResolverFn | None = None,
) -> StructuredTool:
    """Create the SSRF-guarded ``web_fetch`` LangChain tool."""
    active_resolver = resolver if resolver is not None else socket.getaddrinfo

    def web_fetch(url: str, max_chars: int | None = None) -> str:
        current_url = url
        try:
            current_url = validate_public_url(current_url, resolver=active_resolver)
        except ValueError as exc:
            return f"Error: {exc}"

        try:
            with httpx.Client(
                follow_redirects=False,
                timeout=timeout,
                transport=transport,
                headers={"User-Agent": DEFAULT_USER_AGENT},
            ) as client:
                for hop in range(max_redirects + 1):
                    with client.stream("GET", current_url) as response:
                        if response.status_code in _REDIRECT_STATUSES:
                            location = response.headers.get("location")
                            if not location:
                                return (
                                    f"Error: Redirect response ({response.status_code}) "
                                    "missing Location header."
                                )
                            if hop == max_redirects:
                                return f"Error: Exceeded maximum redirects ({max_redirects})."
                            next_url = urljoin(current_url, location)
                            current_url = validate_public_url(next_url, resolver=active_resolver)
                            continue

                        if response.status_code >= 400:
                            return (
                                f"Error: HTTP {response.status_code} while fetching {current_url}."
                            )

                        content_type = response.headers.get("content-type", "")
                        mime = _parse_mime_type(content_type)
                        if mime not in _ALLOWED_CONTENT_TYPES:
                            return (
                                f"Error: Unsupported content type '{mime or 'unknown'}' "
                                f"from {current_url}."
                            )

                        buffer = bytearray()
                        truncated_bytes = False
                        for chunk in response.iter_bytes():
                            remaining = max_bytes - len(buffer)
                            if len(chunk) > remaining:
                                buffer.extend(chunk[:remaining])
                                truncated_bytes = True
                                break
                            buffer.extend(chunk)

                        title, text = extract_readable_text(
                            bytes(buffer),
                            content_type,
                            charset=response.encoding,
                        )
                        header_lines = [f"URL: {current_url}"]
                        if title:
                            header_lines.append(f"Title: {title}")
                        header_lines.append(f"Status: {response.status_code}")
                        header_lines.append(f"Content-Type: {mime}")

                        body_text = text if text else "(no readable text extracted)"
                        if truncated_bytes:
                            body_text = f"{body_text}\n\n[... response truncated at byte limit ...]"
                        output = "\n".join(header_lines) + "\n\n" + body_text
                        if max_chars is not None:
                            return truncate_output(output, max_chars)
                        return output
        except ValueError as exc:
            return f"Error: {exc}"
        except httpx.TimeoutException:
            return f"Error: Request timed out after {timeout}s for {current_url}."
        except httpx.HTTPError as exc:
            return f"Error: Failed to fetch {current_url}: {exc}"

        return f"Error: Exceeded maximum redirects ({max_redirects})."

    return StructuredTool.from_function(
        func=web_fetch,
        name="web_fetch",
        description="Fetch a public HTTP/HTTPS webpage and extract readable text content.",
        args_schema=WebFetchArgs,
        metadata={"risk_level": RiskLevel.READ},
    )
