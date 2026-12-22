"""The Qdrant fold is bounded, and the disk cache is saved before it runs.

Measured 2026-12-05 in a fleet indexing service (75,596 chunks, 12 GiB cap): the
fold turned every vector of a scope into boxed Python floats at once and the
process was memcg-OOM-killed inside it. The disk save came AFTER the fold, so the
run's vectors died with the process and the next "incremental" pass started from
zero. These tests pin both halves: one slice resident at a time, and a cache
file on disk even when the fold never returns.
"""
from __future__ import annotations

import asyncio
import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from awgraph import graph as g  # noqa: E402


def _graph_with(n: int, embedded: bool) -> g.CodeGraph:
    cg = g.CodeGraph.__new__(g.CodeGraph)  # no root on disk needed
    cg.chunks = {}
    for i in range(n):
        cid = f"func_f{i}_deadbeef"
        chunk = g.CodeChunk(id=cid, name=f"f{i}", chunk_type=g.ChunkType.FUNCTION,
                            source_path=f"/x/f{i}.py", start_line=1, end_line=2)
        if embedded:
            chunk.embedding = [0.1, 0.2, 0.3, 0.4]
        cg.chunks[cid] = chunk
    return cg


def _fake_host(monkeypatch, upserts: list) -> None:
    class _Scope:
        def __init__(self, **kw):
            self.kw = kw

    class _Index:
        async def upsert_chunks(self, chunk_dicts, scope=None):
            upserts.append(len(chunk_dicts))
            return len(chunk_dicts)

    monkeypatch.setattr(g._plugins, "code_index", lambda: (lambda: (_Index, _Scope)))
    monkeypatch.setattr(g._plugins, "offload", lambda: None)
    monkeypatch.setattr(g, "_qdrant_fold_refusal", lambda _cg, _cls: "")


def test_fold_builds_and_upserts_one_slice_at_a_time(monkeypatch):
    cg = _graph_with(5, embedded=True)
    built: list = []
    upserts: list = []
    real_build = g.CodeGraph._build_qdrant_chunk_dicts

    def recording_build(chunks):
        built.append(len(chunks))
        return real_build(chunks)

    monkeypatch.setattr(g.CodeGraph, "_build_qdrant_chunk_dicts",
                        staticmethod(recording_build))
    _fake_host(monkeypatch, upserts)
    monkeypatch.setenv("AITHER_CODEGRAPH_QDRANT_SLICE", "2")

    asyncio.run(cg._persist_to_qdrant(batch_size=500))

    assert built == [2, 2, 1], f"the fold materialised more than one slice: {built}"
    assert upserts == [2, 2, 1], f"upserts were not sliced: {upserts}"


@pytest.mark.parametrize("raw", ["", "0", "-5", "lots"])
def test_slice_size_never_becomes_unbounded(monkeypatch, raw):
    monkeypatch.setenv("AITHER_CODEGRAPH_QDRANT_SLICE", raw)
    assert g._qdrant_fold_slice() == g._QDRANT_FOLD_SLICE_DEFAULT


def test_cache_is_on_disk_before_the_fold_runs(monkeypatch, tmp_path):
    cg = _graph_with(6, embedded=False)
    cache = tmp_path / "e.pkl"
    seen_at_fold: list = []

    async def fake_embed(texts, model=None, is_query=False):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    async def dying_fold(self, batch_size=64):
        # What the OOM looked like from the outside: the fold never returns.
        if cache.exists():
            with open(cache, "rb") as fh:
                seen_at_fold.append(len(pickle.load(fh)))
        raise MemoryError("memcg OOM inside the Qdrant fold")

    monkeypatch.setattr(g, "_embed_texts", fake_embed)
    monkeypatch.setattr(g, "_can_embed_queries", lambda: True)
    monkeypatch.setattr(g, "_CHECKPOINT_EVERY", 0)  # only the end-of-run save
    monkeypatch.setattr(g.CodeGraph, "_persist_to_qdrant", dying_fold)
    monkeypatch.setenv("AITHER_CODEGRAPH_QDRANT_PERSIST", "1")

    with pytest.raises(MemoryError):
        asyncio.run(cg.embed_chunks(model="stub", batch_size=2,
                                    cache_path=str(cache), force=False))

    assert seen_at_fold == [6], (
        "the embedding cache was not saved before the Qdrant fold: a process "
        f"killed inside the fold loses the whole run (saw {seen_at_fold})")
