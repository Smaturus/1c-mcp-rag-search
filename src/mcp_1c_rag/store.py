"""Persistent Chroma collections for code and metadata."""

from __future__ import annotations

import contextlib
from typing import Any, cast

import chromadb
from chromadb.api.models.Collection import Collection

from mcp_1c_rag.config import (
    CHROMA_DIR,
    COLLECTION_CODE,
    COLLECTION_METADATA,
    HNSW_SYNC_THRESHOLD,
)
from mcp_1c_rag.index_guard import refuse_if_foreign_writer

# Chroma `include` values used by the retrieval layer.
_INCLUDE_DEFAULT = ["documents", "metadatas", "distances"]


def get_client() -> Any:
    """Open persistent Chroma client under project data/chroma.

    Returns ``Any`` because ``chromadb.PersistentClient`` is a factory function,
    not a type; the concrete client type is an implementation detail of Chroma.

    Refuses while another process holds the indexer lock, so search cannot
    open the base next to the writer.
    """
    refuse_if_foreign_writer()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(name: str, *, reset: bool = False) -> Collection:
    """Get or create a named collection; optionally drop first."""
    client = get_client()
    if reset:
        with contextlib.suppress(Exception):
            client.delete_collection(name)
    metadata: dict[str, Any] = {"hnsw:space": "cosine"}
    if HNSW_SYNC_THRESHOLD > 0:
        metadata["hnsw:sync_threshold"] = HNSW_SYNC_THRESHOLD
    return client.get_or_create_collection(
        name=name,
        metadata=metadata,
    )


def get_code_collection(*, reset: bool = False) -> Collection:
    return get_collection(COLLECTION_CODE, reset=reset)


def get_metadata_collection(*, reset: bool = False) -> Collection:
    return get_collection(COLLECTION_METADATA, reset=reset)


def _flatten(raw: dict[str, Any], include_embeddings: bool = False) -> list[dict[str, Any]]:
    """Convert a Chroma ``get`` response into records with id/text/meta.

    Only ``get`` is flattened here: ``query`` adds one batching level and is
    handled in ``query_collection``. Embeddings may arrive as an ``ndarray``, so
    they are never coerced through a truth test: ``bool(ndarray)`` raises
    ValueError, and a plain ``list`` is already a per-row sequence.
    """
    ids = list(raw.get("ids") or [])
    docs = raw.get("documents")
    metas = raw.get("metadatas")
    embeds: Any = raw.get("embeddings") if include_embeddings else None
    records: list[dict[str, Any]] = []
    for index, doc_id in enumerate(ids):
        record: dict[str, Any] = {
            "id": str(doc_id),
            "text": (docs[index] if docs is not None and index < len(docs) else "") or "",
            "metadata": (
                dict(metas[index] or {}) if metas is not None and index < len(metas) else {}
            ),
        }
        if embeds is not None and index < len(embeds):
            vector = embeds[index]
            if vector is not None:
                record["embedding"] = [float(value) for value in vector]
        records.append(record)
    return records


def query_collection(
    collection: Collection,
    query_embedding: list[float],
    limit: int,
    *,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run nearest-neighbour search and flatten Chroma response.

    ``where`` filters on chunk metadata (``kind_tag``/``name``/``level``/
    ``priority``). Chroma applies it after the ANN pass, so a narrow filter may
    return fewer rows than ``n_results``; callers that need completeness should
    request a wider pool (`scoped` does this explicitly).
    """
    if limit < 1:
        limit = 1
    raw = collection.query(
        # Chroma's stubs type query_embeddings as ndarray; a list of float lists
        # is the documented public form and works at runtime. ``cast`` instead of
        # ``# type: ignore`` keeps mypy --warn-unused-ignores happy in CI, where
        # chromadb may be absent and the argument degrades to Any.
        query_embeddings=cast("Any", [query_embedding]),
        n_results=min(limit, max(collection.count(), 1)),
        where=cast("Any", where),
        include=cast("Any", _INCLUDE_DEFAULT),
    )
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]
    results: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists, strict=False):
        results.append(
            {
                "text": doc or "",
                "metadata": meta or {},
                "distance": dist,
            }
        )
    return results


def get_records(
    collection: Collection,
    *,
    ids: list[str] | None = None,
    where: dict[str, Any] | None = None,
    include_embeddings: bool = False,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Fetch chunks by exact ids or by metadata filter (no ANN, no distances).

    ``ids`` and ``where`` are mutually exclusive in Chroma; passing both is a
    programming error, not a user input, so it raises.
    """
    if ids is not None and where is not None:
        raise ValueError("ids и where взаимоисключающи")
    include = ["documents", "metadatas"]
    if include_embeddings:
        include.append("embeddings")
    kwargs: dict[str, Any] = {"include": include}
    if ids is not None:
        kwargs["ids"] = ids
    if where is not None:
        kwargs["where"] = where
    if limit > 0:
        kwargs["limit"] = limit
    raw = collection.get(**cast("Any", kwargs))
    return _flatten(cast("dict[str, list]", raw), include_embeddings=include_embeddings)


__all__ = [
    "get_client",
    "get_code_collection",
    "get_collection",
    "get_metadata_collection",
    "get_records",
    "query_collection",
]
