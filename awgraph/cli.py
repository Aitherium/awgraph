"""awgraph command line interface.

The library is async and returns dataclasses; most people meeting a tool for the
first time want a terminal command that prints file:line. This module is the thin
translation layer between the two, and deliberately holds no retrieval logic of
its own — anything it could decide differently from ``CodeGraph`` would be a
second implementation to keep in step.

    awgraph index .                     # parse + persist an index for this repo
    awgraph query "retry with backoff"  # ask it a question in English
    awgraph callers send_request        # who calls this
    awgraph calls send_request          # what does this call
    awgraph stats                       # what is in the index
    awgraph selftest                    # prove the install works

Exit codes follow the house rule that silence is not a pass: 0 success, 1 a real
negative answer (no match), 2 the command could not run at all.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, List, Optional

from awgraph import __version__

EXIT_OK = 0
EXIT_EMPTY = 1
EXIT_DEAD = 2
#: How the line `index` prints when it defers (host commit, a busy root) begins.
SKIPPED_PREFIX = "awgraph index: skipped: "


def _fail(msg: str) -> int:
    print("awgraph: " + msg, file=sys.stderr)
    return EXIT_DEAD


def _rel(path: str, root: str) -> str:
    try:
        return os.path.relpath(path, root)
    except (ValueError, OSError):
        return path


async def _open_graph(root: str, build: bool, hydrate: bool = True):
    """Return ``(graph, usable)`` for ``root``.

    ``build`` distinguishes ``index`` (parse the tree) from every read command
    (load the persisted cache). A read that silently re-indexed would turn a
    missing index into a multi-minute pause that looks like a hang.

    ``hydrate`` attaches persisted embedding vectors. It is on by default
    because ``query`` and ``stats`` both need them, and off for the edge
    commands, which touch no vector at all: measured on a 387k-chunk index the
    hydrate step alone costs 34.7 s, in front of a symbol lookup that takes
    0.2 s.
    """
    from awgraph.graph import CodeGraph, _hydrate_embeddings, _load_chunk_cache

    graph = CodeGraph(root_path=root, auto_index=False)
    if build:
        await graph.index_codebase(root)
        return graph, True
    loaded = _load_chunk_cache(graph, root)
    if loaded and graph.chunks and hydrate:
        # The embedding pass persists vectors in a separate cache; without this
        # every read command was keyword-only and `stats` reported 0% forever.
        _hydrate_embeddings(graph)
    return graph, bool(loaded and graph.chunks)


def _chunk_row(c: Any, root: str) -> dict:
    return {
        "name": getattr(c, "name", ""),
        "type": getattr(getattr(c, "chunk_type", None), "value", ""),
        "path": _rel(str(getattr(c, "source_path", "") or ""), root),
        "line": getattr(c, "start_line", 0),
        "signature": getattr(c, "signature", "") or "",
    }


def _print_rows(rows: List[dict], as_json: bool) -> int:
    if as_json:
        print(json.dumps(rows, indent=2))
        return EXIT_OK if rows else EXIT_EMPTY
    if not rows:
        print("no matches")
        return EXIT_EMPTY
    for r in rows:
        loc = (r["path"] + ":" + str(r["line"])) if r["path"] else "(unknown)"
        kind = ("[" + r["type"] + "]") if r["type"] else ""
        print(loc + "  " + kind + " " + r["name"])
        if r["signature"]:
            print("    " + r["signature"].strip()[:160])
    return EXIT_OK


async def cmd_index(args: argparse.Namespace) -> int:
    import time

    from awgraph.graph import _get_data_path, _save_chunk_cache

    target = getattr(args, "path_opt", None) or args.path
    root = os.path.abspath(target)
    if not os.path.isdir(root):
        return _fail("not a directory: " + root)

    from awgraph._admit import GB_INDEX, FullLoadLock, admit_job

    # A full index costs GBs: it never starts on a host already near its commit limit,
    # nor beside another full load of the same root (a second index, a query worker).
    # Either is a SKIP, exit 0 -- the next scheduled run resumes -- printed on a line
    # starting with SKIPPED_PREFIX so a wrapper does not record it as a build.
    why, holder = admit_job("awgraph index", GB_INDEX, "awgraph-index")
    lock = FullLoadLock(root, "index")
    if not why:
        why = lock.acquire()
        if why and holder is not None:
            holder.release()
    if why:
        print(SKIPPED_PREFIX + why + "; next run resumes")
        return EXIT_OK
    holder.start(self_mode=True)  # the host gate's watchdog may shed this run at its kill line
    try:
        t0 = time.perf_counter()
        graph, _ = await _open_graph(root, build=True)
        elapsed = time.perf_counter() - t0
        n = len(graph.chunks)
        if n == 0:
            print("indexed 0 chunks from " + root + " — no importable Python found",
                  file=sys.stderr)
            return EXIT_EMPTY
        _save_chunk_cache(graph, root)
    finally:
        lock.release()
        holder.release()
    print("indexed {0:,} chunks from {1} in {2:.1f}s".format(n, root, elapsed))
    print("cache: " + os.path.dirname(_get_data_path(root, "x")))
    return EXIT_OK


def query_lane_available() -> bool:
    """True when a QUERY can be embedded, i.e. persisted vectors can change an answer.

    Without a lane hybrid_query answers keyword-only, so hydrating the vectors buys
    nothing and is the most expensive step of the load: the vector cache is a pickle of
    boxed Python floats (282k x 1024 on the host repo, ~9 GB transient to read, 2026-11-08).
    """
    try:
        from awgraph.graph import _can_embed_queries
    except ImportError:
        return True
    try:
        return bool(_can_embed_queries())
    except Exception:  # noqa: BLE001 -- unknown = keep the old behaviour (hydrate)
        return True


async def cmd_query(args: argparse.Namespace) -> int:
    root = os.path.abspath(args.path)
    text = args.text
    if getattr(args, "hints", None):
        extra = " ".join(h.strip() for h in args.hints.split(",") if h.strip())
        if extra:
            text = f"{text} {extra}"
    if not getattr(args, "local", False):
        # One warm graph per host: a shared server that already holds this root
        # answers without this process loading the index (gigabytes per call).
        from awgraph import shared

        rows = await asyncio.to_thread(shared.query, root, text, args.k)
        if isinstance(rows, shared.Deferred):
            return _deferred(rows.reason, args.json)
        if rows is not None:
            return _print_rows(rows, args.json)
    graph, ok = await _open_graph(root, build=False, hydrate=query_lane_available())
    if not ok:
        return _fail("no index for " + root + " — run: awgraph index " + args.path)
    from awgraph.space import EmbeddingSpaceMismatch

    try:
        chunks = await graph.hybrid_query(text, max_results=args.k)
    except EmbeddingSpaceMismatch as exc:
        # Exit 2, not 1: no search ran, so "no matches" would be a false negative.
        return _fail(str(exc))
    chunks = await _tokengate_filter(text, chunks)
    return _print_rows([_chunk_row(c, root) for c in chunks], args.json)


def _deferred(reason: str, as_json: bool) -> int:
    """The shared server declined to load the graph now: say so, never load it here.

    Exit 2, not 1: no search ran, so "no matches" would be a false negative.
    """
    if as_json:
        print("[]")
    print("awgraph: the shared graph server deferred this query (" + reason + "); "
          "not loading the index here, which is the load it just refused. Retry "
          "later, or pass --local to load it in this process anyway.", file=sys.stderr)
    return EXIT_DEAD


async def _tokengate_filter(text, chunks):
    """Context selection after retrieval — PASS-THROUGH unless it is provably safe.

    ``awgraph`` is a brick: it must run alone, so ``lib`` is imported lazily and
    only when the AitherOS retrieval selector is actually installed. The
    selector itself is promotion-gated (the active TokenGate checkpoint has to
    have passed the natural-text eval), so outside AitherOS, or before a gate
    passes, this returns the input list unchanged.
    """
    if len(chunks) < 2:
        return chunks
    try:
        from lib.retrieval import tokengate_selector as selector
    except ImportError:
        return chunks
    try:
        picked = await selector.aselect([getattr(c, "content", "") or "" for c in chunks], text)
    except Exception:  # noqa: BLE001 - an optimisation layer never breaks the query
        return chunks
    return [chunks[i] for i in picked.index] if picked else chunks



def _answer_from_store(symstore, side: str, args: argparse.Namespace,
                       direction: str, root: str) -> int:
    """Print an edge answer that came from the sidecar.

    A caller list that hit the store's ceiling says so on stderr, because a
    truncated list printed as-is is indistinguishable from a complete one —
    and the symbols that hit the ceiling are precisely the ones somebody is
    trying to understand the blast radius of.
    """
    answer = symstore.lookup(side, args.symbol, direction, root)
    if answer is None:
        print("no symbol named " + repr(args.symbol) + " in the index")
        return EXIT_EMPTY
    rows, total = answer
    if total > len(rows):
        print("awgraph: showing {0} of {1} {2} — the rest were not stored "
              "(see MAX_STORED_EDGES)".format(len(rows), total, direction),
              file=sys.stderr)
    return _print_rows(rows, args.json)


async def _edges(args: argparse.Namespace, direction: str) -> int:
    """Answer ``callers`` / ``calls``, from the sidecar store when it is current.

    The sidecar is a projection of the chunk cache holding only symbols and
    edges, so this path never deserialises bodies or vectors. When it is
    missing or was built from an older cache it is rebuilt here — once — from
    the chunk cache this command had to load anyway.
    """
    from awgraph import symbols as symstore
    from awgraph.graph import _get_data_path

    root = os.path.abspath(args.path)
    chunk_cache = _get_data_path(root, "codegraph_chunks.pkl")
    side = symstore.store_path(root)

    if symstore.is_fresh(side, chunk_cache):
        return _answer_from_store(symstore, side, args, direction, root)

    graph, ok = await _open_graph(root, build=False, hydrate=False)
    if not ok:
        return _fail("no index for " + root + " — run: awgraph index " + args.path)
    if os.path.exists(chunk_cache):
        try:
            symstore.build(graph.chunks.values(), side, derived_from=chunk_cache)
        except Exception as exc:  # noqa: BLE001 - a cold answer beats a crash
            print("awgraph: could not write the symbol store (" + str(exc)
                  + ") — answering from the chunk cache", file=sys.stderr)
        else:
            return _answer_from_store(symstore, side, args, direction, root)

    matches = [c for c in graph.chunks.values()
               if getattr(c, "name", "") == args.symbol]
    if not matches:
        matches = [c for c in graph.chunks.values()
                   if str(getattr(c, "name", "")).split(".")[-1] == args.symbol]
    if not matches:
        print("no symbol named " + repr(args.symbol) + " in the index")
        return EXIT_EMPTY

    names: List[str] = []
    for c in matches:
        edge = "called_by" if direction == "callers" else "calls"
        names.extend(getattr(c, edge, []) or [])

    by_name = {getattr(c, "name", ""): c for c in graph.chunks.values()}
    seen = set()
    rows: List[dict] = []
    for nm in names:
        if nm in seen:
            continue
        seen.add(nm)
        hit = by_name.get(nm)
        if hit is not None:
            rows.append(_chunk_row(hit, root))
        else:
            # An edge whose target is outside the indexed tree (a stdlib or
            # third-party call). Reported rather than dropped: silently showing
            # only resolvable edges understates the fan-out.
            rows.append({"name": nm, "type": "external", "path": "",
                         "line": 0, "signature": ""})
    return _print_rows(rows, args.json)


def _space_status(graph: Any) -> dict:
    """Index space vs active space; never raises (stats must always print)."""
    try:
        from awgraph.graph import space_status

        return space_status(graph)
    except Exception as exc:  # noqa: BLE001 -- e.g. an unknown AITHER_EMBED_SPACE
        return {"index": {}, "index_recorded": False, "active": {},
                "match": "unknown", "reason": str(exc)}


def _space_lines(status: dict, embedded: int) -> List[str]:
    """The `stats` lines that answer: would a query search the space it was built in?"""
    from awgraph import space

    active = status.get("active") or {}
    if embedded == 0:
        index_text = "no vectors"
    elif status.get("index_recorded"):
        index_text = space.describe(status.get("index"))
    else:
        dim = (status.get("index") or {}).get("dim")
        index_text = "unknown space (no space record){0}".format(
            ", %d-d" % dim if dim else "")
    active_text = (space.describe(active) + " via " + str(active.get("lane"))
                   if active.get("model") else "no embedding lane")
    match = status.get("match", "unknown")
    reason = status.get("reason") or ""
    lines = ["embedding space: index = {0} | active = {1} | match: {2}{3}".format(
        index_text, active_text, match.upper() if match == "no" else match,
        " (" + reason + ")" if reason else "")]
    if match == "no":
        lines.append("  semantic search is REFUSED until the index is rebuilt: "
                     + space.REBUILD_HINT)
    return lines


async def cmd_stats(args: argparse.Namespace) -> int:
    root = os.path.abspath(args.path)
    graph, ok = await _open_graph(root, build=False)
    if not ok:
        return _fail("no index for " + root + " — run: awgraph index " + args.path)

    by_type: dict = {}
    embedded = 0
    for c in graph.chunks.values():
        key = getattr(getattr(c, "chunk_type", None), "value", "?")
        by_type[key] = by_type.get(key, 0) + 1
        if getattr(c, "embedding", None) is not None:
            embedded += 1
    total = len(graph.chunks)
    coverage = round(embedded / total, 4) if total else 0.0
    out = {
        "root": root,
        "chunks": total,
        "by_type": by_type,
        "files": len(getattr(graph, "by_file", {}) or {}),
        "embedded_chunks": embedded,
        "embedding_coverage": coverage,
        "embedding_space": _space_status(graph),
    }
    if args.json:
        print(json.dumps(out, indent=2))
        return EXIT_OK

    print("root:   " + root)
    print("chunks: {0:,} across {1:,} files".format(total, out["files"]))
    for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print("  {0:<10} {1:,}".format(k, v))
    # Coverage prints unconditionally, including 0%. Without an embedding backend
    # hybrid_query silently degrades to keyword scoring and still returns ten
    # confident results, so "is the semantic half actually on?" must be
    # answerable without reading the source.
    print("embeddings: {0:,}/{1:,} chunks ({2:.1f}%)".format(
        embedded, total, coverage * 100))
    if embedded == 0:
        print("  note: no embeddings — queries are keyword-only "
              "(see README: embeddings)")
    for line in _space_lines(out["embedding_space"], embedded):
        print(line)
    return EXIT_OK


_SELFTEST_SRC = '''
class BackoffPolicy:
    """Backoff policy for flaky calls."""

    def next_delay(self, attempt: int) -> float:
        """Exponential delay with a ceiling."""
        return min(2.0 ** attempt, 30.0)


def send_request(url: str) -> str:
    """Send one request, retrying on failure."""
    policy = BackoffPolicy()
    return _do_send(url, policy)


def _do_send(url: str, policy: BackoffPolicy) -> str:
    return url
'''


async def cmd_selftest(_args: argparse.Namespace) -> int:
    """Index a throwaway package and prove retrieval really returns it."""
    import tempfile

    failures: List[str] = []
    with tempfile.TemporaryDirectory() as td:
        os.environ["AWGRAPH_CACHE_DIR"] = os.path.join(td, ".cache")
        pkg = os.path.join(td, "pkg")
        os.makedirs(pkg, exist_ok=True)
        with open(os.path.join(pkg, "client.py"), "w", encoding="utf-8") as fh:
            fh.write(_SELFTEST_SRC)

        graph, _ = await _open_graph(td, build=True)
        names = {getattr(c, "name", "") for c in graph.chunks.values()}
        for want in ("send_request", "BackoffPolicy", "BackoffPolicy.next_delay"):
            if want not in names:
                failures.append("chunk missing: " + want)

        hits = await graph.hybrid_query("retry a request when it fails",
                                        max_results=5)
        if not hits:
            failures.append("hybrid_query returned nothing for a matching question")
        elif not any(str(getattr(h, "source_path", "") or "") for h in hits):
            failures.append("results carry no source_path — locations unusable")

        # A CONTROL, because the assertion above passes on a retriever that
        # returns everything. Ask about something the corpus does not contain;
        # it must not outrank the real question.
        noise = await graph.hybrid_query(
            "kubernetes ingress tls certificate rotation", max_results=5)
        if hits and len(noise) >= len(hits):
            failures.append(
                "control query matched as widely as the real one "
                "({0} vs {1}) — scoring on noise".format(len(noise), len(hits)))

    if failures:
        for f in failures:
            print("FAIL: " + f, file=sys.stderr)
        return EXIT_DEAD
    print("SELF-TEST PASS — indexed, retrieved, and the control query stayed quiet")
    return EXIT_OK


async def _ensure_symbol_store(root: str, raw_path: str) -> Optional[str]:
    """Ensure the sidecar symbol store exists and is fresh for ``root``."""
    from awgraph import symbols as symstore
    from awgraph.graph import _get_data_path

    chunk_cache = _get_data_path(root, "codegraph_chunks.pkl")
    side = symstore.store_path(root)
    if symstore.is_fresh(side, chunk_cache):
        return side
    graph, ok = await _open_graph(root, build=False, hydrate=False)
    if not ok:
        return None
    if os.path.exists(chunk_cache):
        symstore.build(graph.chunks.values(), side, derived_from=chunk_cache)
        return side
    return None


async def cmd_symbols(args: argparse.Namespace) -> int:
    from awgraph import symbols as symstore

    root = os.path.abspath(args.path)
    side = await _ensure_symbol_store(root, args.path)
    if side is None:
        return _fail("no index for " + root + " — run: awgraph index " + args.path)
    rows = symstore.list_symbols(
        side,
        pattern=getattr(args, "pattern", "") or "",
        kind=getattr(args, "kind", "") or "",
        root=root,
        limit=getattr(args, "limit", 100),
    )
    return _print_rows(rows, args.json)


async def cmd_impact(args: argparse.Namespace) -> int:
    from awgraph import symbols as symstore

    root = os.path.abspath(args.path)
    side = await _ensure_symbol_store(root, args.path)
    if side is None:
        return _fail("no index for " + root + " — run: awgraph index " + args.path)
    report = symstore.impact(
        side,
        args.symbol,
        root=root,
        max_depth=getattr(args, "depth", 3),
        limit=getattr(args, "limit", 200),
    )
    if report is None:
        print("no symbol named " + repr(args.symbol) + " in the index")
        return EXIT_EMPTY
    if args.json:
        print(json.dumps(report, indent=2))
        return EXIT_OK
    print(
        "impact for {0}: {1} direct, {2} transitive across {3} file(s) (max depth {4})".format(
            report["symbol"],
            report["direct_count"],
            report["transitive_count"],
            len(report["affected_files"]),
            report["max_depth"],
        )
    )
    for group_label, items in (("direct", report["direct"]), ("transitive", report["transitive"])):
        for r in items:
            loc = (r["path"] + ":" + str(r["line"])) if r["path"] else "(external)"
            print(f"  [d={r['depth']} {group_label}] {loc}  {r['name']}  (via {r['via']})")
    if report["truncated"]:
        print("awgraph: impact results truncated (see --limit / MAX_STORED_EDGES)",
              file=sys.stderr)
    return EXIT_OK


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--path", default=".", help="repository root (default: .)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="awgraph",
        description="A code knowledge graph for agents: symbols, call paths, "
                    "and hybrid keyword+semantic search.",
    )
    ap.add_argument("--version", action="version",
                    version="awgraph " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index",
                             help="parse a repository and persist its index")
    p_index.add_argument("path", nargs="?", default=".")
    p_index.add_argument("--path", dest="path_opt", default=None,
                         help="repository root (alias for positional path)")
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="ask the index a question in English")
    p_query.add_argument("text")
    p_query.add_argument("-k", type=int, default=10, help="results to return")
    p_query.add_argument(
        "--hints", default=None,
        help="comma-separated scoping terms (paths, symbols) appended to the query. "
             "Measured 2026-08-25 on a 7-query localization benchmark: hit@10 rises "
             "0.571 -> 0.857 when the caller's hints are supplied. Appended, never used "
             "as a filter: a filter would EXCLUDE the right answer on a wrong hint, "
             "whereas appending only re-weights.")
    p_query.add_argument(
        "--local", action="store_true",
        help="load the index in this process; never ask a host-shared graph server "
             "(same as AWGRAPH_SHARED=0)")
    _add_common(p_query)
    p_query.set_defaults(func=cmd_query)

    p_callers = sub.add_parser("callers", help="what calls this symbol")
    p_callers.add_argument("symbol")
    _add_common(p_callers)
    p_callers.set_defaults(func=lambda a: _edges(a, "callers"))

    p_calls = sub.add_parser("calls", help="what this symbol calls")
    p_calls.add_argument("symbol")
    _add_common(p_calls)
    p_calls.set_defaults(func=lambda a: _edges(a, "calls"))

    p_symbols = sub.add_parser("symbols", help="list indexed symbols (optionally filtered)")
    p_symbols.add_argument("pattern", nargs="?", default="",
                           help="optional case-insensitive substring on name or path")
    p_symbols.add_argument(
        "--kind", default="", help="filter by symbol kind (function, class, method)"
    )
    p_symbols.add_argument("--limit", type=int, default=100, help="max symbols to return")
    _add_common(p_symbols)
    p_symbols.set_defaults(func=cmd_symbols)

    p_impact = sub.add_parser("impact", help="transitive caller blast radius for a symbol")
    p_impact.add_argument("symbol")
    p_impact.add_argument("--depth", type=int, default=3, help="max transitive hops (default: 3)")
    p_impact.add_argument("--limit", type=int, default=200, help="max affected callers to return")
    _add_common(p_impact)
    p_impact.set_defaults(func=cmd_impact)

    p_stats = sub.add_parser("stats", help="what is in the index")
    _add_common(p_stats)
    p_stats.set_defaults(func=cmd_stats)

    p_self = sub.add_parser("selftest",
                            help="prove this install indexes and retrieves")
    p_self.set_defaults(func=cmd_selftest)

    sub.add_parser("mcp", help="serve over MCP stdio for a coding agent")
    return ap


#: OpenBLAS sizes per-thread buffers when numpy loads: at its default 24 threads,
#: `import numpy` alone committed 760 MB on a 32-core host, in every awgraph process and
#: every parse-pool worker (2 threads: 50 MB, measured 2026-11-08). awgraph's BLAS work is
#: one matrix-vector product per query, so the CLI caps it unless the caller chose.
BLAS_THREADS = "2"


def _limit_blas_threads() -> None:
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(var, BLAS_THREADS)


def main(argv: Optional[List[str]] = None) -> int:
    # GENERATED doctor intercept (gen_aw_doctor.py) -- do not edit
    _dv = locals().get("argv")
    if (_dv if _dv is not None else __import__("sys").argv[1:])[:1] == ["doctor"]:
        from ._doctor import report
        return report()
    # GENERATED repo-state intercept (gen_aw_doctor.py) -- do not edit
    try:
        from awgit import state as _aw_state
    except Exception:
        _aw_state = None
    if _aw_state is not None:
        _sv = locals().get("argv")
        if _aw_state.cli_banner(_sv if _sv is not None else __import__("sys").argv[1:]):
            return 0
    args = build_parser().parse_args(argv)
    _limit_blas_threads()
    # A read command must never outlive its caller holding the full index in memory
    # (8-12 GB): see _guard.py for the measured incident and the limits.
    from awgraph._guard import install as _guard

    _guard(args.cmd)
    if args.cmd == "mcp":
        # Not routed through asyncio.run below: the MCP server owns its own loop
        # and blocks until the client disconnects.
        from awgraph.mcp_server import main as mcp_main

        return mcp_main()
    try:
        return asyncio.run(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # a CLI must not hand a user a traceback
        return _fail(type(exc).__name__ + ": " + str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
