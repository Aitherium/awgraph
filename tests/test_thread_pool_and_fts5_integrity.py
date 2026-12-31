"""Invariants: thread-pool indexing never duplicates or crashes on empty trees,
and CodeGraphStore FTS5 external-content triggers leave no ghost index entries."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from awgraph.graph import ChunkType, CodeChunk, CodeGraph
from awgraph.store import CodeGraphStore


def test_thread_pool_empty_tree_does_not_crash(tmp_path, monkeypatch):
    """Regression: empty tree under AWGRAPH_PARSE_POOL=thread raised UnboundLocalError."""
    monkeypatch.setenv("AWGRAPH_PARSE_POOL", "thread")
    monkeypatch.setenv("AWGRAPH_CACHE_DIR", str(tmp_path / ".cache"))
    empty = tmp_path / "empty_repo"
    empty.mkdir()

    cg = CodeGraph(root_path=str(empty), auto_index=False)
    asyncio.run(cg.index_codebase(str(empty)))
    assert len(cg.chunks) == 0


def test_thread_pool_does_not_duplicate_parsed_files(tmp_path, monkeypatch):
    """Regression: stray post-batch loop re-awaited the final batch and doubled results."""
    monkeypatch.setenv("AWGRAPH_PARSE_POOL", "thread")
    monkeypatch.setenv("AWGRAPH_CACHE_DIR", str(tmp_path / ".cache"))
    src = tmp_path / "repo"
    src.mkdir()
    (src / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (src / "b.py").write_text("def beta():\n    return alpha()\n", encoding="utf-8")

    cg = CodeGraph(root_path=str(src), auto_index=False)
    asyncio.run(cg.index_codebase(str(src)))
    names = [c.name for c in cg.chunks.values()]
    assert names.count("alpha") == 1
    assert names.count("beta") == 1


def test_store_fts5_delete_and_update_leave_no_ghost_tokens(tmp_path):
    """External-content FTS5 tables require the special 'delete' command in triggers;
    raw `DELETE FROM chunks_fts` left stale inverted-index entries behind."""
    st = CodeGraphStore(os.path.join(str(tmp_path), "cg.db"))
    try:
        c1 = CodeChunk(
            id="fn_a",
            name="alpha_token",
            chunk_type=ChunkType.FUNCTION,
            source_path="x.py",
            start_line=1,
            end_line=3,
            docstring="initial docstring",
        )
        c2 = CodeChunk(
            id="fn_b",
            name="beta_token",
            chunk_type=ChunkType.FUNCTION,
            source_path="y.py",
            start_line=1,
            end_line=3,
            docstring="second docstring",
        )
        st.put(c1)
        st.put(c2)
        assert [cid for cid, _ in st.fts_search("alpha_token")] == ["fn_a"]

        # Replace with a new name: raw FTS inverted index must NOT retain alpha_token.
        c1_new = CodeChunk(
            id="fn_a",
            name="gamma_token",
            chunk_type=ChunkType.FUNCTION,
            source_path="x.py",
            start_line=1,
            end_line=3,
            docstring="updated docstring",
        )
        st.put(c1_new)
        raw_alpha = st.conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'alpha_token'"
        ).fetchall()
        assert raw_alpha == []
        assert [cid for cid, _ in st.fts_search("gamma_token")] == ["fn_a"]

        # In-place SQL UPDATE must also purge the old name from FTS5.
        with st.conn:
            st.conn.execute(
                "UPDATE chunks SET name = 'delta_token' WHERE id = 'fn_a'"
            )
        assert st.fts_search("gamma_token") == []
        assert [cid for cid, _ in st.fts_search("delta_token")] == ["fn_a"]

        # Delete must leave FTS5 clean and passing SQLite's own integrity-check.
        assert st.delete("fn_a") is True
        raw_delta = st.conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'delta_token'"
        ).fetchall()
        assert raw_delta == []
        st.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")

        # Punctuated / malformed FTS queries degrade to quoted literal search cleanly.
        assert st.fts_search("") == []
        assert st.fts_search("beta-token \"unterminated") == []
        assert [cid for cid, _ in st.fts_search("beta_token")] == ["fn_b"]
    finally:
        st.close()
