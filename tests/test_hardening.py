"""Regression tests for configuration bounds, dense vector safety, and reranker guards."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from copilot.config import AgentConfig
from copilot.dense import (
    ARTIFACT_VERSION,
    DOCS_FILE,
    META_FILE,
    TERMS_FILE,
    TERMS_LIST,
    DenseVectors,
)
from copilot.llm import LLMReranker
from copilot.slots import ConversationState


def _write_dense_fixture(directory: Path, dim: int = 4) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    packer = struct.Struct(f"<{dim}e").pack
    (directory / DOCS_FILE).write_bytes(packer(1.0, 0.0, 0.0, 0.0))
    (directory / TERMS_FILE).write_bytes(packer(1.0, 0.0, 0.0, 0.0))
    (directory / TERMS_LIST).write_text("cotton\n", encoding="utf-8")
    (directory / META_FILE).write_text(
        json.dumps(
            {
                "version": ARTIFACT_VERSION,
                "kind": "lsa",
                "dim": dim,
                "docs": 1,
                "terms": 1,
                "catalog_digest": "d1",
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"gate_min_constraints": -1}, "gate_min_constraints"),
        ({"gate_list_size": 0}, "gate_list_size"),
        ({"gate_max_turn": -1}, "gate_max_turn"),
        ({"llm_rerank_depth": 0}, "llm_rerank_depth"),
        ({"min_candidates": 0}, "min_candidates"),
        ({"global_fallback_limit": 0}, "global_fallback_limit"),
        ({"mmr_lambda": 1.2}, "mmr_lambda"),
        ({"mmr_lambda": -0.1}, "mmr_lambda"),
        ({"override_decay": -0.5}, "override_decay"),
    ],
)
def test_agent_config_rejects_out_of_bounds_parameters(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        AgentConfig(**overrides).validate()


def test_dense_vectors_context_manager_closes_handles(tmp_path: Path) -> None:
    path = _write_dense_fixture(tmp_path / "dense")
    with DenseVectors(path, catalog_digest="d1") as vectors:
        assert vectors.available() is True
        assert vectors.similarity((1.0, 0.0, 0.0, 0.0), 0) == pytest.approx(1.0, abs=1e-3)
    assert vectors.available() is False
    assert vectors.similarity((1.0, 0.0, 0.0, 0.0), 0) == 0.0


def test_dense_vectors_ignores_query_with_wrong_dimension(tmp_path: Path) -> None:
    path = _write_dense_fixture(tmp_path / "dense", dim=4)
    with DenseVectors(path, catalog_digest="d1") as vectors:
        assert vectors.similarity((1.0, 0.0), 0) == 0.0


def test_dense_vectors_survives_empty_binary_file(tmp_path: Path) -> None:
    path = _write_dense_fixture(tmp_path / "dense", dim=4)
    (path / TERMS_FILE).write_bytes(b"")
    vectors = DenseVectors(path, catalog_digest="d1")
    assert vectors.available() is False


def test_llm_reranker_call_without_client_raises_cleanly() -> None:
    class _DummyIndex:
        titles = ["item a", "item b"]

    reranker = LLMReranker(AgentConfig(use_llm_rerank=True))
    with pytest.raises(RuntimeError, match="not initialised"):
        reranker._call(ConversationState(session_id="s"), _DummyIndex(), [0, 1])  # type: ignore[arg-type]
