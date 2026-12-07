"""Regression tests for P0-04: pickle HMAC secret hardening and migration verification."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import inspect
import os
import pickle
import stat
from pathlib import Path

import pytest

from awgraph.store import CodeGraphStore


def _graph_mod():
    return importlib.import_module("awgraph.graph")


class _ExploitPayload:
    """Malicious pickle gadget that writes a marker file if unpickled."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (
            exec,
            (f"open({self.marker!r}, 'w').write('pwned')",),
        )


def test_no_hardcoded_default_hmac_secret_in_source():
    src = inspect.getsource(_graph_mod())
    assert "aither-pickle-hmac-default" not in src


def test_pickle_hmac_key_fails_closed_when_missing(tmp_path, monkeypatch):
    G = _graph_mod()
    monkeypatch.delenv("AITHER_INTERNAL_SECRET", raising=False)
    monkeypatch.setenv("AWGRAPH_HMAC_KEY_FILE", str(tmp_path / "missing.key"))

    with pytest.raises(RuntimeError, match="not configured"):
        G._pickle_hmac_key()


def test_forged_default_key_hmac_rejected_without_secret(tmp_path, monkeypatch):
    G = _graph_mod()
    monkeypatch.delenv("AITHER_INTERNAL_SECRET", raising=False)
    monkeypatch.setenv("AWGRAPH_HMAC_KEY_FILE", str(tmp_path / "missing.key"))

    pkl = tmp_path / "evil.pkl"
    pkl.write_bytes(pickle.dumps({"x": 1}))
    forged = hmac.new(
        b"aither-pickle-hmac-default", pkl.read_bytes(), hashlib.sha256
    ).hexdigest()
    (tmp_path / "evil.pkl.hmac").write_text(forged, encoding="utf-8")

    assert G._verify_pickle_hmac(str(pkl)) is False


def test_per_host_key_file_created_0600_and_rejects_default_forgery(tmp_path, monkeypatch):
    G = _graph_mod()
    monkeypatch.delenv("AITHER_INTERNAL_SECRET", raising=False)
    key_file = tmp_path / "state" / "hmac.key"
    monkeypatch.setenv("AWGRAPH_HMAC_KEY_FILE", str(key_file))

    pkl = tmp_path / "cache.pkl"
    pkl.write_bytes(pickle.dumps({"ok": True}))
    G._write_pickle_hmac(str(pkl))

    assert key_file.is_file()
    mode = stat.S_IMODE(os.stat(key_file).st_mode)
    assert mode == 0o600
    assert G._verify_pickle_hmac(str(pkl)) is True

    # Overwrite sidecar with forgery signed by old hardcoded key -> rejected
    forged = hmac.new(
        b"aither-pickle-hmac-default", pkl.read_bytes(), hashlib.sha256
    ).hexdigest()
    (tmp_path / "cache.pkl.hmac").write_text(forged, encoding="utf-8")
    assert G._verify_pickle_hmac(str(pkl)) is False


def test_insecure_key_file_permissions_and_symlink_rejected(tmp_path, monkeypatch):
    G = _graph_mod()
    monkeypatch.delenv("AITHER_INTERNAL_SECRET", raising=False)
    key_file = tmp_path / "world.key"
    key_file.write_text("a" * 64 + "\n", encoding="utf-8")
    os.chmod(key_file, 0o644)
    monkeypatch.setenv("AWGRAPH_HMAC_KEY_FILE", str(key_file))

    with pytest.raises(RuntimeError, match="insecure permissions"):
        G._pickle_hmac_key()

    # Symlinked key file must also be refused
    os.chmod(key_file, 0o600)
    link = tmp_path / "link.key"
    link.symlink_to(key_file)
    monkeypatch.setenv("AWGRAPH_HMAC_KEY_FILE", str(link))
    with pytest.raises(RuntimeError, match="symlink"):
        G._pickle_hmac_key()


def test_migrate_from_pickle_blocks_unverified_and_forged_rce(tmp_path, monkeypatch):
    G = _graph_mod()
    monkeypatch.setenv("AITHER_INTERNAL_SECRET", "real-production-secret-32bytes!!")
    marker = tmp_path / "rce_marker.txt"
    evil_pkl = tmp_path / "evil_chunks.pkl"
    evil_pkl.write_bytes(pickle.dumps(_ExploitPayload(str(marker))))
    db_path = tmp_path / "out.db"

    # 1. Unsigned pickle (no .hmac sidecar) must be refused without unpickling
    with pytest.raises(ValueError, match="unverified or tampered"):
        CodeGraphStore.migrate_from_pickle(str(evil_pkl), str(db_path))
    assert not marker.exists()

    # 2. Forged with old hardcoded default key must be refused without unpickling
    forged = hmac.new(
        b"aither-pickle-hmac-default", evil_pkl.read_bytes(), hashlib.sha256
    ).hexdigest()
    (tmp_path / "evil_chunks.pkl.hmac").write_text(forged, encoding="utf-8")
    with pytest.raises(ValueError, match="unverified or tampered"):
        CodeGraphStore.migrate_from_pickle(str(evil_pkl), str(db_path))
    assert not marker.exists()

    # 3. Even a validly signed pickle containing arbitrary exec global must be blocked
    evil_pkl2 = tmp_path / "signed_evil.pkl"
    evil_pkl2.write_bytes(pickle.dumps(_ExploitPayload(str(marker))))
    G._write_pickle_hmac(str(evil_pkl2))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        CodeGraphStore.migrate_from_pickle(str(evil_pkl2), str(db_path))
    assert not marker.exists()


def test_migrate_from_pickle_allows_valid_signed_codechunks(tmp_path, monkeypatch):
    G = _graph_mod()
    monkeypatch.setenv("AITHER_INTERNAL_SECRET", "real-production-secret-32bytes!!")
    chunk = G.CodeChunk(
        id="fn_1",
        name="hello",
        chunk_type=G.ChunkType.FUNCTION,
        source_path="demo.py",
        start_line=1,
        end_line=3,
        signature="def hello():",
        docstring="Say hi",
        body_preview="def hello():\n    return 'hi'",
    )
    pkl_path = tmp_path / "valid_chunks.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"fn_1": chunk}, f)
    G._write_pickle_hmac(str(pkl_path))

    db_path = tmp_path / "migrated.db"
    CodeGraphStore.migrate_from_pickle(str(pkl_path), str(db_path))

    with CodeGraphStore(str(db_path)) as store:
        assert store.count() == 1
        loaded = store.get("fn_1")
        assert loaded is not None
        assert loaded.name == "hello"
        assert loaded.chunk_type == G.ChunkType.FUNCTION
