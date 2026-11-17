"""Scoped retrieval по метаданным: лестница L0→L3 (docs/TZ_METADATA_RAG.md, §4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcp_1c_rag import scoped, search_modes, store  # noqa: E402
from mcp_1c_rag.models import Candidate  # noqa: E402

OBJECTS = [
    {
        "kind": "Document",
        "kind_ru": "Документ",
        "name": "Заказ",
        "attributes": [
            {"name": "Контрагент", "synonym": "Покупатель", "types": ["cfg:CatalogRef.Контрагенты"]},
            {"name": "Организация", "synonym": "", "types": ["cfg:CatalogRef.Организации"]},
        ],
        "tabular_sections": [
            {
                "name": "Товары",
                "synonym": "",
                "attributes": [{"name": "Номенклатура", "synonym": "Товар", "types": []}],
            }
        ],
    },
    {
        "kind": "Catalog",
        "kind_ru": "Справочник",
        "name": "Контрагенты",
        "attributes": [{"name": "ИНН", "synonym": "", "types": ["xs:string"]}],
        "tabular_sections": [],
    },
]


def _write_objects(tmp_path: Path) -> Path:
    path = tmp_path / "objects.jsonl"
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in OBJECTS) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def index(tmp_path: Path) -> scoped.FocusIndex:
    return scoped.FocusIndex.load(_write_objects(tmp_path))


def _matches(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    if "$and" in where:
        return all(_matches(metadata, clause) for clause in where["$and"])
    for key, expected in where.items():
        value = metadata.get(key)
        if isinstance(expected, dict) and "$in" in expected:
            if value not in expected["$in"]:
                return False
        elif value != expected:
            return False
    return True


class FakeCollection:
    """Минимальный двойник Chroma Collection: get(ids|where) и query."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.get_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []

    def count(self) -> int:
        return len(self.records)

    def get(
        self,
        *,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
        limit: int = 0,
    ) -> dict[str, list]:
        self.get_calls.append({"ids": ids, "where": where, "include": include, "limit": limit})
        rows = list(self.records)
        if ids is not None:
            wanted = set(ids)
            rows = [row for row in rows if row["id"] in wanted]
        if where is not None:
            rows = [row for row in rows if _matches(row["metadata"], where)]
        if limit and limit > 0:
            rows = rows[:limit]
        payload: dict[str, list] = {
            "ids": [row["id"] for row in rows],
            "documents": [row.get("text", "") for row in rows],
            "metadatas": [row.get("metadata", {}) for row in rows],
        }
        if include and "embeddings" in include:
            payload["embeddings"] = [row.get("embedding") for row in rows]
        return payload

    def query(self, **kwargs: Any) -> dict[str, list]:
        self.query_calls.append(kwargs)
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}


def make_record(
    chunk_id: str,
    *,
    kind_tag: str = "Document",
    name: str = "Заказ",
    level: str = "attr",
    field_name: str = "",
    embedding: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "text": f"{name} · {field_name or chunk_id}",
        "metadata": {
            "kind_tag": kind_tag,
            "name": name,
            "level": level,
            "field": field_name or chunk_id.rsplit(":", 1)[-1],
            "source": f"{kind_tag}/{name}.xml",
        },
        "embedding": embedding or [1.0, 0.0],
    }


# --- Словарь синонимов и разрешение focus ------------------------------------


def test_focus_index_collects_fields_and_synonyms(index: scoped.FocusIndex) -> None:
    assert index.available
    assert index.fields[("Document", "Заказ")] == frozenset({"Контрагент", "Организация", "Номенклатура"})
    assert index.synonyms[("Document", "Заказ")]["покупатель"] == frozenset({"Контрагент"})


def test_resolve_focus_maps_synonym_to_canonical(index: scoped.FocusIndex) -> None:
    resolved, notes = scoped.resolve_focus(
        scoped.Focus(kind_tag="Document", name="Заказ", field="Покупатель"), index
    )
    assert resolved.field == "Контрагент"
    assert notes == ["synonym_resolved"]


def test_resolve_focus_keeps_canonical_field(index: scoped.FocusIndex) -> None:
    resolved, notes = scoped.resolve_focus(
        scoped.Focus(kind_tag="Document", name="Заказ", field="Организация"), index
    )
    assert resolved.field == "Организация"
    assert notes == []


def test_resolve_focus_fills_kind_by_name(index: scoped.FocusIndex) -> None:
    resolved, _ = scoped.resolve_focus(scoped.Focus(name="Контрагенты"), index)
    assert resolved.kind_tag == "Catalog"


def test_resolve_focus_unknown_object_raises(index: scoped.FocusIndex) -> None:
    with pytest.raises(scoped.FocusError, match="focus_not_found"):
        scoped.resolve_focus(scoped.Focus(name="НетТакого"), index)


def test_resolve_focus_unknown_field_raises(index: scoped.FocusIndex) -> None:
    with pytest.raises(scoped.FocusError, match="focus_not_found"):
        scoped.resolve_focus(
            scoped.Focus(kind_tag="Document", name="Заказ", field="НетТакого"), index
        )


def test_resolve_focus_without_index_passes_through(tmp_path: Path) -> None:
    empty = scoped.FocusIndex.load(tmp_path / "missing.jsonl")
    focus = scoped.Focus(kind_tag="Document", name="Заказ", field="Контрагент")
    resolved, notes = scoped.resolve_focus(focus, empty)
    assert resolved == focus
    assert notes == []


# --- where / id ---------------------------------------------------------------


def test_build_where_combines_clauses() -> None:
    where = scoped.build_where(
        scoped.Focus(kind_tag="Document", name="Заказ", level="attr"), priority_floor="medium"
    )
    assert where == {
        "$and": [
            {"kind_tag": "Document"},
            {"name": "Заказ"},
            {"level": {"$in": ["attr", "реквизит"]}},
            {"priority": {"$in": ["high", "medium"]}},
        ]
    }


def test_build_where_single_clause_is_plain_dict() -> None:
    assert scoped.build_where(scoped.Focus(kind_tag="Document")) == {"kind_tag": "Document"}
    assert scoped.build_where(scoped.Focus()) == {}


def test_build_where_rejects_unknown_priority_floor() -> None:
    with pytest.raises(ValueError, match="priority_floor"):
        scoped.build_where(scoped.Focus(name="Заказ"), priority_floor="critical")


def test_object_id_prefix_ends_with_colon() -> None:
    assert scoped.object_id_prefix(scoped.Focus(kind_tag="Document", name="Заказ")) == (
        "metaobj:Document:Заказ:"
    )
    assert scoped.object_id_prefix(scoped.Focus(name="Заказ")) is None


def test_candidate_ids_cover_ascii_and_legacy_levels() -> None:
    ids = scoped.candidate_ids(
        scoped.Focus(kind_tag="Document", name="Заказ", field="Контрагент")
    )
    assert ids == [
        "metaobj:Document:Заказ:attr:Контрагент",
        "metaobj:Document:Заказ:реквизит:Контрагент",
    ]
    assert scoped.candidate_ids(
        scoped.Focus(kind_tag="Document", name="Заказ", field="Контрагент", level="dim")
    ) == [
        "metaobj:Document:Заказ:dim:Контрагент",
        "metaobj:Document:Заказ:измерение:Контрагент",
    ]


# --- лестница -----------------------------------------------------------------


def test_scoped_search_l0_exact_id(index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    coll = FakeCollection([make_record("metaobj:Document:Заказ:attr:Контрагент", field_name="Контрагент")])
    monkeypatch.setattr(search_modes, "get_collection", lambda name: coll)

    def no_embed(text: str) -> list[float]:
        raise AssertionError("L0 не должен считать эмбеддинг")

    monkeypatch.setattr(scoped, "embed_query", no_embed)
    result = scoped.scoped_search(
        "реквизит Контрагент",
        focus=scoped.Focus(kind_tag="Document", name="Заказ", field="Контрагент"),
        index=index,
    )
    assert result.resolved_by == "exact_id"
    assert [c.id for c in result.candidates] == ["metaobj:Document:Заказ:attr:Контрагент"]
    assert result.candidates[0].source_scores == {"exact_id": 1.0}


def test_scoped_search_l0_uses_synonym(
    index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    coll = FakeCollection([make_record("metaobj:Document:Заказ:attr:Контрагент", field_name="Контрагент")])
    monkeypatch.setattr(search_modes, "get_collection", lambda name: coll)
    monkeypatch.setattr(scoped, "embed_query", lambda text: [1.0, 0.0])
    result = scoped.scoped_search(
        "покупатель",
        focus=scoped.Focus(kind_tag="Document", name="Заказ", field="Покупатель"),
        index=index,
    )
    assert result.resolved_by == "exact_id"
    assert "synonym_resolved" in result.notes
    assert result.focus is not None and result.focus.field == "Контрагент"


def test_scoped_search_l1_ranks_by_cosine(
    index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    coll = FakeCollection(
        [
            make_record("a", level="attr", field_name="Организация", embedding=[0.0, 1.0]),
            make_record("b", level="attr", field_name="Контрагент", embedding=[1.0, 0.0]),
        ]
    )
    monkeypatch.setattr(search_modes, "get_collection", lambda name: coll)
    monkeypatch.setattr(scoped, "embed_query", lambda text: [1.0, 0.0])
    result = scoped.scoped_search(
        "контрагент", focus=scoped.Focus(kind_tag="Document", name="Заказ"), index=index
    )
    assert result.resolved_by == "object_scope"
    assert [c.id for c in result.candidates] == ["b", "a"]
    assert result.candidates[0].score == pytest.approx(1.0)
    assert result.where == {"$and": [{"kind_tag": "Document"}, {"name": "Заказ"}]}


def test_scoped_search_l1_overflow_goes_to_filtered(
    index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    coll = FakeCollection(
        [make_record(f"c{i}", field_name="Контрагент") for i in range(3)]
    )
    monkeypatch.setattr(search_modes, "get_collection", lambda name: coll)
    captured: dict[str, Any] = {}

    def fake_search(query: str, **kwargs: Any) -> list[Candidate]:
        captured.update(kwargs)
        return [Candidate(id="x", text="t", metadata={}, score=1.0)]

    monkeypatch.setattr(search_modes, "search", fake_search)
    result = scoped.scoped_search(
        "контрагент",
        focus=scoped.Focus(kind_tag="Document", name="Заказ"),
        index=index,
        max_l1_chunks=2,
    )
    assert result.resolved_by == "object_filtered"
    assert captured["where"] == {"$and": [{"kind_tag": "Document"}, {"name": "Заказ"}]}
    assert captured["id_prefix"] == "metaobj:Document:Заказ:"
    assert coll.get_calls[-1]["limit"] == 3  # max_l1_chunks + 1


def test_scoped_search_without_focus_is_global(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_search(query: str, **kwargs: Any) -> list[Candidate]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(search_modes, "search", fake_search)
    result = scoped.scoped_search("контрагент", focus=scoped.Focus(), top_k=7)
    assert result.resolved_by == "global"
    assert result.notes == ["no_focus"]
    assert "where" not in captured
    assert captured["top_k"] == 7


def test_scoped_search_incomplete_focus_is_global(
    index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        search_modes, "search", lambda query, **kwargs: []
    )
    result = scoped.scoped_search(
        "контрагент", focus=scoped.Focus(field="Контрагент"), index=index
    )
    assert result.resolved_by == "global"
    assert "focus_incomplete" in result.notes


def test_scoped_search_reports_exact_id_miss(
    index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    coll = FakeCollection([make_record("other", field_name="Другое")])
    monkeypatch.setattr(search_modes, "get_collection", lambda name: coll)
    monkeypatch.setattr(scoped, "embed_query", lambda text: [1.0, 0.0])
    result = scoped.scoped_search(
        "покупатель",
        focus=scoped.Focus(kind_tag="Document", name="Заказ", field="Покупатель"),
        index=index,
    )
    assert result.resolved_by == "object_scope"
    assert "exact_id_miss" in result.notes


# --- проброс where через слой поиска -----------------------------------------


def test_vector_search_forwards_where(monkeypatch: pytest.MonkeyPatch) -> None:
    coll = FakeCollection([make_record("a")])
    monkeypatch.setattr(store, "get_collection", lambda name: coll)
    search_modes.vector_search(
        "q", top_k=3, query_embedding=[0.0, 1.0], where={"kind_tag": "Document"}
    )
    assert coll.query_calls, "query должен быть вызван"
    assert coll.query_calls[-1]["where"] == {"kind_tag": "Document"}


def test_hybrid_search_filters_both_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    vector_kwargs: dict[str, Any] = {}
    lexical_kwargs: dict[str, Any] = {}

    def fake_vector(query: str, **kwargs: Any) -> list[Candidate]:
        vector_kwargs.update(kwargs)
        return [Candidate(id="v", text="t", metadata={})]

    def fake_bm25(query: str, **kwargs: Any) -> list[tuple[str, float]]:
        lexical_kwargs.update(kwargs)
        return [("l", 1.0)]

    monkeypatch.setattr(search_modes, "vector_search", fake_vector)
    monkeypatch.setattr(search_modes, "bm25_search", fake_bm25)
    monkeypatch.setattr(search_modes, "rrf_fuse", lambda *a, **k: {"v": 1.0, "l": 1.0})
    monkeypatch.setattr(search_modes, "rrf_order", lambda fused: ["v", "l"])
    monkeypatch.setattr(
        search_modes, "get_collection", lambda name: FakeCollection([])
    )
    search_modes.hybrid_search(
        "q", top_k=5, where={"name": "Заказ"}, id_prefix="metaobj:Document:Заказ:"
    )
    assert vector_kwargs["where"] == {"name": "Заказ"}
    assert lexical_kwargs["id_prefix"] == "metaobj:Document:Заказ:"


def test_search_does_not_pass_filters_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Без фильтра вызовы остаются прежними: внешние двойники не ломаются."""
    captured: dict[str, Any] = {}

    def fake_impl(query: str, top_k: int, mode: str | None, collection: str, **kwargs: Any) -> list[Candidate]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(search_modes, "_search_impl", fake_impl)
    search_modes.search("q", top_k=5, max_per_source=0)
    assert captured == {"context": None}


def test_get_records_rejects_ids_and_where_together() -> None:
    with pytest.raises(ValueError, match="взаимоисключающи"):
        store.get_records(FakeCollection([]), ids=["a"], where={"name": "X"})  # type: ignore[arg-type]

# --- MCP tool surface ---------------------------------------------------------


def test_search_tool_rejects_focus_for_code_collection() -> None:
    from mcp_1c_rag import server

    out = server.search("q", collection="code_proc", focus_object="Заказ")
    assert "metadata_xml" in out


def test_search_tool_uses_scoped_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_1c_rag import server

    captured: dict[str, Any] = {}

    def fake_scoped(query: str, **kwargs: Any) -> scoped.ScopedResult:
        captured.update(kwargs)
        return scoped.ScopedResult(
            candidates=[
                Candidate(id="metaobj:Document:Заказ:attr:Контрагент", text="Документ Заказ · реквизит Контрагент", metadata={"kind_tag": "Document", "name": "Заказ"}, score=1.0)
            ],
            resolved_by="exact_id",
            notes=["synonym_resolved"],
            focus=scoped.Focus(kind_tag="Document", name="Заказ", field="Контрагент"),
        )

    monkeypatch.setattr(server.scoped, "scoped_search", fake_scoped)
    out = server.search(
        "покупатель",
        collection="metadata_xml",
        focus_kind="Document",
        focus_object="Заказ",
        focus_field="Покупатель",
    )
    assert out.startswith("Скоуп:")
    assert "точное совпадение по id" in out
    assert "синоним поля разрешён" in out
    assert captured["collection"] == "metadata_xml"
    assert captured["focus"].field == "Покупатель"  # разрешение делает scoped, не сервер


def test_search_tool_focus_defaults_to_metadata_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp_1c_rag import server

    captured: dict[str, Any] = {}

    def fake_scoped(query: str, **kwargs: Any) -> scoped.ScopedResult:
        captured.update(kwargs)
        return scoped.ScopedResult(candidates=[], resolved_by="global", notes=[])

    monkeypatch.setattr(server.scoped, "scoped_search", fake_scoped)
    server.search("q", focus_object="Заказ")
    assert captured["collection"] == server.COLLECTION_METADATA


def test_search_schema_exposes_focus_arguments() -> None:
    import asyncio

    from mcp_1c_rag import server

    tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}
    props = tools["search"].input_schema["properties"]
    assert {"focus_kind", "focus_object", "focus_field", "focus_level", "priority_floor"} <= set(props)

def test_get_records_accepts_ndarray_embeddings() -> None:
    """Chroma отдаёт embeddings как ndarray: truth-test по нему недопустим."""
    import numpy as np

    class NpCollection:
        def get(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "ids": ["a"],
                "documents": ["t"],
                "metadatas": [{"kind_tag": "Document"}],
                "embeddings": np.asarray([[1.0, 0.0]], dtype=np.float32),
            }

    records = store.get_records(NpCollection(), where={"kind_tag": "Document"}, include_embeddings=True)  # type: ignore[arg-type]
    assert records[0]["embedding"] == [1.0, 0.0]

def test_l1_ties_are_broken_by_id(
    index: scoped.FocusIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Равные косинусы не должны зависеть от порядка строк Chroma."""
    coll = FakeCollection(
        [
            make_record("z", field_name="Контрагент", embedding=[1.0, 0.0]),
            make_record("a", field_name="Организация", embedding=[1.0, 0.0]),
        ]
    )
    monkeypatch.setattr(search_modes, "get_collection", lambda name: coll)
    monkeypatch.setattr(scoped, "embed_query", lambda text: [1.0, 0.0])
    result = scoped.scoped_search(
        "реквизит", focus=scoped.Focus(kind_tag="Document", name="Заказ"), index=index
    )
    assert [c.id for c in result.candidates] == ["a", "z"]


def test_enum_boost_reorders_enum_chunks() -> None:
    from mcp_1c_rag.models import Candidate

    candidates = [
        Candidate(id="attr", text="t", metadata={"kind_tag": "Catalog", "name": "X"}, score=0.9),
        Candidate(id="enum", text="t", metadata={"kind_tag": "Enum", "name": "X"}, score=0.6),
        Candidate(id="obj", text="t", metadata={"kind_tag": "Document", "name": "X"}, score=0.8),
    ]
    out = search_modes.enum_boost("значения перечисления X", candidates, 3)
    assert [c.id for c in out] == ["enum", "attr", "obj"]


def test_enum_boost_is_noop_without_enum_word() -> None:
    from mcp_1c_rag.models import Candidate

    candidates = [
        Candidate(id="a", text="t", metadata={"kind_tag": "Catalog", "name": "X"}, score=0.9),
        Candidate(id="b", text="t", metadata={"kind_tag": "Enum", "name": "X"}, score=0.6),
    ]
    out = search_modes.enum_boost("реквизиты справочник X", candidates, 2)
    assert [c.id for c in out] == ["a", "b"]
