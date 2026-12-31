"""Invariants: CLI/MCP symbols & impact blast radius, `--path` on `index`,
URI-safe symbol store paths, MCP embedding hydration, and registry tenant isolation."""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from awgraph import cli, mcp_server, symbols
from awgraph.graph import ChunkType, CodeChunk, _write_pickle_hmac
from awgraph.registry import CodeGraphRegistry

CHAIN_SRC = """\
def leaf_op(x: int) -> int:
    return x + 1


def middle_op(x: int) -> int:
    return leaf_op(x) * 2


def top_entry(x: int) -> int:
    return middle_op(x)


def cycle_a(n: int) -> int:
    return cycle_b(n - 1) if n > 0 else 0


def cycle_b(n: int) -> int:
    return cycle_a(n - 1) if n > 0 else 0
"""


def test_index_flag_path_symbols_and_impact_cli_and_mcp(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AWGRAPH_CACHE_DIR", str(tmp_path / ".cache"))
    monkeypatch.setenv("AWGRAPH_ADMIT_COMMIT_PCT", "0")
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "chain.py").write_text(CHAIN_SRC, encoding="utf-8")

    # Both `awgraph index --path DIR` (used by awsh) and `awgraph index DIR` must work.
    rc = cli.main(["index", "--path", str(repo)])
    assert rc == cli.EXIT_OK
    capsys.readouterr()

    # `awgraph symbols` lists and filters symbols from the sidecar store.
    assert cli.main(["symbols", "_op", "--kind", "function", "--json", "--path", str(repo)]) == 0
    syms = json.loads(capsys.readouterr().out)
    sym_names = {s["name"] for s in syms}
    assert {"leaf_op", "middle_op"} <= sym_names
    assert "top_entry" not in sym_names

    # `awgraph impact` reports both direct and transitive callers with depth & via.
    assert cli.main(["impact", "leaf_op", "--depth", "3", "--json", "--path", str(repo)]) == 0
    imp = json.loads(capsys.readouterr().out)
    assert imp["symbol"] == "leaf_op"
    assert [r["name"] for r in imp["direct"]] == ["middle_op"]
    assert [r["name"] for r in imp["transitive"]] == ["top_entry"]
    assert imp["transitive"][0]["depth"] == 2
    assert imp["transitive"][0]["via"] == "middle_op"
    assert imp["affected_files"] == ["chain.py"]

    # Mutual recursion must terminate cleanly without looping forever.
    assert cli.main(["impact", "cycle_a", "--depth", "5", "--json", "--path", str(repo)]) == 0
    cyc = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in cyc["direct"]] == ["cycle_b"]
    assert cyc["transitive"] == []

    # Unknown symbol exits 1 honestly.
    assert cli.main(["impact", "no_such_symbol", "--path", str(repo)]) == cli.EXIT_EMPTY
    capsys.readouterr()

    # MCP surface parity (testable without the optional `mcp` SDK).
    mcp_imp = json.loads(asyncio.run(mcp_server.resolve_impact("leaf_op", str(repo))))
    assert mcp_imp["total_affected"] == 2
    mcp_syms = asyncio.run(mcp_server.resolve_symbols(str(repo), pattern="leaf_op"))
    assert "leaf_op" in mcp_syms


def test_mcp_open_hydrates_persisted_embeddings(tmp_path, monkeypatch):
    """Regression: mcp_server._open never hydrated vectors, so code_stats showed 0%."""
    from awgraph import graph as graph_mod

    monkeypatch.setenv("AWGRAPH_CACHE_DIR", str(tmp_path / ".cache"))
    repo = tmp_path / "vec_repo"
    repo.mkdir()
    (repo / "mod.py").write_text("def target_fn():\n    return 42\n", encoding="utf-8")

    graph, ok = asyncio.run(mcp_server._open(str(repo), build=True))
    assert ok and graph.chunks
    emb_path = tmp_path / "default_emb.pkl"
    vecs = {cid: [0.25] * 8 for cid in graph.chunks}
    with open(emb_path, "wb") as fh:
        pickle.dump(vecs, fh, protocol=pickle.HIGHEST_PROTOCOL)
    _write_pickle_hmac(str(emb_path))
    monkeypatch.setattr(graph_mod, "_embedding_cache_path", lambda: str(emb_path))

    hydrated, ok2 = asyncio.run(mcp_server._open(str(repo), build=False, hydrate=True))
    assert ok2
    assert any(c.embedding is not None for c in hydrated.chunks.values())


def test_symbol_store_opens_when_path_contains_hash_or_question_mark(tmp_path):
    """SQLite URI mode breaks on raw `#` / `?` unless percent-encoded."""
    tricky = tmp_path / "c#proj"
    tricky.mkdir()
    side = str(tricky / "codegraph_symbols.sqlite")
    chunk = CodeChunk(
        id="fn_1",
        name="alpha",
        chunk_type=ChunkType.FUNCTION,
        source_path=str(tricky / "a.py"),
        start_line=1,
        end_line=2,
        calls=["beta"],
    )
    symbols.build([chunk], side)
    assert symbols.is_fresh(side, "") is True
    got = symbols.lookup(side, "alpha", "calls", root=str(tricky))
    assert got is not None and got[0][0]["name"] == "beta"
    assert symbols.list_symbols(side, pattern="alpha")[0]["name"] == "alpha"


def test_registry_enforces_tenant_isolation_and_async_indexing(tmp_path, monkeypatch):
    monkeypatch.setenv("AWGRAPH_CACHE_DIR", str(tmp_path / ".cache"))
    repo = tmp_path / "tenant_repo"
    repo.mkdir()
    (repo / "svc.py").write_text("def handle_req():\n    return 'ok'\n", encoding="utf-8")

    reg = CodeGraphRegistry()
    # load_config must no-op cleanly when _CONFIG_PATH is None in public package.
    reg.load_config()

    cg = reg.register_root(str(repo), label="svc", tenant_id="tenant_a")
    assert cg is not None
    # Another non-platform tenant must be refused access to tenant_a's root.
    with pytest.raises(PermissionError):
        reg.register_root(str(repo), label="hijack", tenant_id="tenant_b")

    # index_all_roots must invoke async CodeGraph.index_codebase cleanly.
    asyncio.run(reg.index_all_roots())
    assert any(c.name == "handle_req" for c in cg.chunks.values())
