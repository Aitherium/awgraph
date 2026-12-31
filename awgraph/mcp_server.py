"""An MCP server for awgraph — one config line, any coding agent.

    pip install "awgraph[mcp]"

then point a client at `awgraph mcp`:

    {"mcpServers": {"awgraph": {"command": "awgraph", "args": ["mcp"]}}}

That works for Claude Code, Cursor, Windsurf, Zed, and anything else speaking MCP
over stdio. The agent gains structural code search — symbols, signatures, callers
and callees — instead of pasting grep output into its own context.

WHY THIS EXISTS
---------------
The engine was previously reachable only two ways: as a Python import, or through
a full agent runtime. Both are a large ask for someone who just wants their
editor's agent to stop grepping. MCP is the format coding agents already consume,
so onboarding becomes one line of JSON instead of an integration.

DESIGN NOTES THAT MATTER
------------------------
**The index is per-repository and cached on disk**, so `code_index` is a one-time
cost per project and every later call is a load. The cache lives outside the
repository, so pointing this at someone else's checkout never writes into it.

**A missing index is reported, never silently built.** An agent calling
`code_search` against an unindexed repo gets a message telling it to run
`code_index` first, rather than a multi-minute pause that reads as a hang and
usually gets killed — leaving no index and no explanation.

**Empty results say which kind of empty they are.** "No matches" and "no index"
are different answers with different fixes, and an agent that cannot tell them
apart concludes the repository does not contain what it is looking for and stops.

SDK VERSION
-----------
Written against the `mcp` 2.x `MCPServer` API and pinned to it. 1.x exposed a
different surface (`Server` with `@list_tools()` / `@call_tool()` decorators)
which 2.0 removed — code written for one raises `AttributeError` on the other.
That is not hypothetical: the first version of this module was written against a
1.x installed locally, passed its tests, and failed on a clean install because
pip resolved 2.0. Pinning is what keeps the tested version and the shipped
version the same one.
"""

from __future__ import annotations

import json
import os
from typing import Any

_INSTALL_HINT = (
    "The MCP server needs the `mcp` package: pip install \"awgraph[mcp]\". "
    "Raised rather than degraded, because an MCP server that starts and serves "
    "no tools looks to the client exactly like a server with nothing to offer."
)


def _rel(path: str, root: str) -> str:
    try:
        return os.path.relpath(path, root)
    except (ValueError, OSError):
        return path


async def _open(root: str, build: bool, hydrate: bool = True):
    from awgraph.graph import (
        CodeGraph,
        _hydrate_embeddings,
        _load_chunk_cache,
        _save_chunk_cache,
    )

    graph = CodeGraph(root_path=root, auto_index=False)
    if build:
        await graph.index_codebase(root)
        _save_chunk_cache(graph, root)
        return graph, True
    loaded = _load_chunk_cache(graph, root)
    if loaded and graph.chunks and hydrate:
        _hydrate_embeddings(graph)
    return graph, bool(loaded and graph.chunks)


def _fmt(chunks: list, root: str) -> str:
    if not chunks:
        return ("No matches. The index exists, so this is a real negative answer "
                "rather than a missing index.")
    return "\n".join(json.dumps(_row(c, root)) for c in chunks)


def _row(c: Any, root: str) -> dict:
    row = {
        "name": getattr(c, "name", ""),
        "type": getattr(getattr(c, "chunk_type", None), "value", ""),
        "file": _rel(str(getattr(c, "source_path", "") or ""), root),
        "line": getattr(c, "start_line", 0),
        "signature": (getattr(c, "signature", "") or "").strip()[:300],
        "calls": list(getattr(c, "calls", []) or [])[:15],
        "called_by": list(getattr(c, "called_by", []) or [])[:15],
    }
    # Present only inside a host that defines canonical keys; standalone output is
    # unchanged. Derived from the path at read time, never stored.
    from awgraph.graph import chunk_entity_keys

    keys = chunk_entity_keys(c, root)
    key = keys.get("symbol") or keys.get("file")
    if key:
        row["entity_key"] = key
    return row


async def resolve_edges(symbol: str, path: str, edge: str) -> str:
    """Answer a callers/calls question for the MCP tools.

    Module level, not nested inside ``build_server``, for two reasons: it is
    the half of this file that can be tested without the ``mcp`` package
    installed, and it is the half that must stay in step with the CLI. Both
    surfaces read the same sidecar store, so an agent and a terminal never get
    different answers to the same question.
    """
    from awgraph import symbols as symstore
    from awgraph.graph import _get_data_path

    root = os.path.abspath(path)
    chunk_cache = _get_data_path(root, "codegraph_chunks.pkl")
    side = symstore.store_path(root)
    direction = "callers" if edge == "called_by" else "calls"

    if not symstore.is_fresh(side, chunk_cache):
        graph, ok = await _open(root, build=False, hydrate=False)
        if not ok:
            return _no_index(root)
        if os.path.exists(chunk_cache):
            try:
                symstore.build(graph.chunks.values(), side, derived_from=chunk_cache)
            except Exception:  # noqa: BLE001 - fall back to the in-memory graph
                return _edges_from_graph(graph, symbol, edge, root)
        else:
            return _edges_from_graph(graph, symbol, edge, root)

    answer = symstore.lookup(side, symbol, direction, root)
    if answer is None:
        return (f"No symbol named {symbol!r} in the index. It may be defined "
                "outside this repository, or the index may predate it.")
    rows, total = answer
    resolved = [r for r in rows if r.get("type") != "external"]
    external = [r["name"] for r in rows if r.get("type") == "external"]
    if not resolved and not external:
        return ("No matches. The index exists, so this is a real negative answer "
                "rather than a missing index.")
    text = "\n".join(json.dumps({
        "name": r["name"],
        "type": r["type"],
        "file": r["path"],
        "line": r["line"],
        "signature": (r["signature"] or "").strip()[:300],
    }) for r in resolved) or "No resolvable edges inside this repository."
    if external:
        text += ("\n\nOutside this repository (stdlib or third party): "
                 + ", ".join(external[:25]))
    if total > len(rows):
        text += (f"\n\nShowing {len(rows)} of {total} {direction}; the rest were "
                 "not stored. Treat this as a fan-out too large to enumerate, "
                 "not as the complete list.")
    return text


async def _ensure_sidecar(root: str) -> str | None:
    from awgraph import symbols as symstore
    from awgraph.graph import _get_data_path

    chunk_cache = _get_data_path(root, "codegraph_chunks.pkl")
    side = symstore.store_path(root)
    if symstore.is_fresh(side, chunk_cache):
        return side
    graph, ok = await _open(root, build=False, hydrate=False)
    if not ok:
        return None
    if os.path.exists(chunk_cache):
        symstore.build(graph.chunks.values(), side, derived_from=chunk_cache)
        return side
    return None


async def resolve_impact(symbol: str, path: str, max_depth: int = 3, limit: int = 100) -> str:
    """Transitive caller blast-radius answer from the sidecar store."""
    from awgraph import symbols as symstore

    root = os.path.abspath(path)
    side = await _ensure_sidecar(root)
    if side is None:
        return _no_index(root)
    report = symstore.impact(side, symbol, root=root, max_depth=max_depth, limit=limit)
    if report is None:
        return (f"No symbol named {symbol!r} in the index. It may be defined "
                "outside this repository, or the index may predate it.")
    return json.dumps(report)


async def resolve_symbols(
    path: str, pattern: str = "", kind: str = "", limit: int = 100
) -> str:
    """List/filter indexed symbols from the sidecar store."""
    from awgraph import symbols as symstore

    root = os.path.abspath(path)
    side = await _ensure_sidecar(root)
    if side is None:
        return _no_index(root)
    rows = symstore.list_symbols(side, pattern=pattern, kind=kind, root=root, limit=limit)
    if not rows:
        return ("No matches. The index exists, so this is a real negative answer "
                "rather than a missing index.")
    return "\n".join(json.dumps(r) for r in rows)


def _edges_from_graph(graph, symbol: str, edge: str, root: str) -> str:
    """The pre-sidecar path, kept for when the store cannot be written."""
    matches = [c for c in graph.chunks.values()
               if getattr(c, "name", "") == symbol
               or str(getattr(c, "name", "")).split(".")[-1] == symbol]
    if not matches:
        return (f"No symbol named {symbol!r} in the index. It may be defined "
                "outside this repository, or the index may predate it.")
    names: list = []
    seen = set()
    for c in matches:
        for nm in getattr(c, edge, []) or []:
            if nm not in seen:
                seen.add(nm)
                names.append(nm)
    by_name = {getattr(c, "name", ""): c for c in graph.chunks.values()}
    text = _fmt([by_name[n] for n in names if n in by_name], root)
    external = [n for n in names if n not in by_name]
    if external:
        # Reported rather than dropped: showing only resolvable edges
        # understates the fan-out and hides third-party coupling.
        text += ("\n\nOutside this repository (stdlib or third party): "
                 + ", ".join(external[:25]))
    return text


def format_shared_rows(rows: list) -> str:
    """``code_search`` text for hits a host-shared graph server returned.

    The server sends no call edges; ``code_callers`` / ``code_calls`` answer those
    from the sidecar store without loading the index.
    """
    if not rows:
        return ("No matches. The index exists, so this is a real negative answer "
                "rather than a missing index.")
    return "\n".join(json.dumps({
        "name": r["name"], "type": r["type"], "file": r["path"], "line": r["line"],
        "signature": (r["signature"] or "").strip()[:300],
    }) for r in rows)


def format_deferred(reason: str) -> str:
    """``code_search`` text when the shared server put its graph load off."""
    return (f"Code search is deferred, not empty: the shared graph server is not "
            f"loading the index right now ({reason}). Nothing was searched, so do not "
            "read this as 'no matches'. Use a text search (grep / rg) for now, or "
            "retry in a few minutes.")


def _no_index(root: str) -> str:
    return (f"No index for {root}. Run the `code_index` tool on this path first "
            "(one-time per repository; cached on disk outside the repo). Not "
            "built automatically here because indexing a large tree takes "
            "minutes and would read to you as a hung call.")


def build_server():
    """Construct the MCP server. Raises ImportError if `mcp` is absent."""
    try:
        from mcp.server import MCPServer
    except ImportError as exc:  # pragma: no cover - exercised by a bare install
        raise ImportError(_INSTALL_HINT) from exc

    server = MCPServer(
        name="awgraph",
        instructions=(
            "Structural code search over a repository. Call code_index once per repo, "
            "then code_search / code_callers / code_calls / code_impact / code_symbols. "
            "Results are symbols with file and line, not file text."),
    )

    @server.tool(
        name="code_index",
        description=("Index a repository so the other tools can answer it. "
                     "One-time per repo; cached on disk outside the repo."),
    )
    async def code_index(path: str) -> str:
        """Parse a repository into a symbol index.

        Args:
            path: Repository root. An absolute path is preferred.
        """
        root = os.path.abspath(path)
        if not os.path.isdir(root):
            return f"Not a directory: {root}"
        graph, _ = await _open(root, build=True)
        n = len(graph.chunks)
        if n == 0:
            # The reason matters and differs: with the multilang extra this
            # really is an empty tree, without it the files may be there and
            # simply unparseable. Reporting "Python only" in both cases sent a
            # user with a TypeScript repo looking for a bug that did not exist.
            from awgraph import multilang  # noqa: PLC0415

            ok, why = multilang.available()
            if ok:
                langs = len(multilang.supported_extensions())
                return (f"Indexed 0 chunks from {root} — nothing indexable found "
                        f"({langs} extensions supported, documents included).")
            return (f"Indexed 0 chunks from {root} — no importable Python found, "
                    f"and multi-language indexing is unavailable ({why}). "
                    "Install awgraph[multilang] to index other languages and docs.")
        return f"Indexed {n:,} chunks from {root}."

    @server.tool(
        name="code_search",
        description=("Find code by MEANING as well as keyword. Returns symbols "
                     "with file, line, signature, calls and callers."),
    )
    async def code_search(query: str, path: str, limit: int = 10, hints: str = "") -> str:
        """Search the index.

        Args:
            query: Natural language description or a symbol name.
            path: Repository root that was indexed.
            limit: Maximum results.
            hints: Optional comma-separated scoping terms (paths, symbols).
        """
        root = os.path.abspath(path)
        lim = max(1, min(int(limit), 100))
        text = query
        if hints:
            extra = " ".join(h.strip() for h in hints.split(",") if h.strip())
            if extra:
                text = f"{text} {extra}"
        import asyncio  # noqa: PLC0415

        from awgraph import shared  # noqa: PLC0415
        from awgraph.cli import query_lane_available  # noqa: PLC0415
        from awgraph.space import EmbeddingSpaceMismatch  # noqa: PLC0415

        rows = await asyncio.to_thread(shared.query, root, text, lim)
        if isinstance(rows, shared.Deferred):
            return format_deferred(rows.reason)
        if rows is not None:
            return format_shared_rows(rows)
        graph, ok = await _open(root, build=False, hydrate=query_lane_available())
        if not ok:
            return _no_index(root)
        try:
            hits = await graph.hybrid_query(text, max_results=lim)
        except EmbeddingSpaceMismatch as exc:
            return f"Search refused (embedding space mismatch): {exc}"
        return _fmt(hits, root)

    async def _edges(symbol: str, path: str, edge: str) -> str:
        return await resolve_edges(symbol, path, edge)

    @server.tool(name="code_callers", description="What calls this symbol.")
    async def code_callers(symbol: str, path: str) -> str:
        """Find callers of a symbol.

        Args:
            symbol: Function, method or class name.
            path: Repository root that was indexed.
        """
        return await _edges(symbol, path, "called_by")

    @server.tool(name="code_calls", description="What this symbol calls.")
    async def code_calls(symbol: str, path: str) -> str:
        """Find what a symbol calls.

        Args:
            symbol: Function, method or class name.
            path: Repository root that was indexed.
        """
        return await _edges(symbol, path, "calls")

    @server.tool(
        name="code_impact",
        description=(
            "Transitive caller blast radius for a symbol "
            "(direct + multi-hop callers and affected files)."
        ),
    )
    async def code_impact(symbol: str, path: str, max_depth: int = 3, limit: int = 100) -> str:
        """Compute transitive callers and affected files for a symbol.

        Args:
            symbol: Function, method or class name.
            path: Repository root that was indexed.
            max_depth: Maximum transitive hops (1..10, default 3).
            limit: Maximum affected symbols to return.
        """
        return await resolve_impact(symbol, path, max_depth=max_depth, limit=limit)

    @server.tool(
        name="code_symbols",
        description=(
            "List indexed symbols from the fast sidecar store, "
            "optionally filtered by substring or kind."
        ),
    )
    async def code_symbols(
        path: str, pattern: str = "", kind: str = "", limit: int = 100
    ) -> str:
        """List indexed symbols.

        Args:
            path: Repository root that was indexed.
            pattern: Optional case-insensitive substring on symbol name or file path.
            kind: Optional symbol kind filter (function, class, method).
            limit: Maximum symbols to return.
        """
        return await resolve_symbols(path, pattern=pattern, kind=kind, limit=limit)

    @server.tool(
        name="code_stats",
        description=("What is in the index, including embedding coverage — "
                     "0% means search is keyword-only."),
    )
    async def code_stats(path: str) -> str:
        """Report index contents and embedding coverage.

        Args:
            path: Repository root that was indexed.
        """
        root = os.path.abspath(path)
        graph, ok = await _open(root, build=False, hydrate=True)
        if not ok:
            return _no_index(root)
        total = len(graph.chunks)
        embedded = sum(1 for c in graph.chunks.values()
                       if getattr(c, "embedding", None) is not None)
        by_type: dict[str, int] = {}
        for c in graph.chunks.values():
            key = getattr(getattr(c, "chunk_type", None), "value", "?")
            by_type[key] = by_type.get(key, 0) + 1
        payload: dict[str, Any] = {
            "root": root, "chunks": total, "by_type": by_type,
            "embedded_chunks": embedded,
            "embedding_coverage": round(embedded / total, 4) if total else 0.0,
        }
        note = ("" if embedded else
                " NOTE: no embeddings — search is keyword-only, which is silent "
                "at query time (results still look confident).")
        return json.dumps(payload) + note

    return server


def main(argv: list[str] | None = None) -> int:
    """Serve over stdio. Blocks until the client disconnects."""
    import asyncio
    import sys

    try:
        server = build_server()
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        asyncio.run(server.run_stdio_async())
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
