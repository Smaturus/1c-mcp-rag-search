"""Scoped retrieval по метаданным: L0 exact id → L1 object scope → L2 filtered → L3 global.

Соответствие ТЗ ``docs/TZ_METADATA_RAG.md``, §4. ChromaDB не умеет ``$like`` по
``id`` и не фильтрует по ``id`` в ``where``, поэтому скоуп строится из полей
metadata (``kind_tag``/``name``/``level``), а не из строки идентификатора.

Порядок разрешения запроса:

* **L0** — точный id чанка (``metaobj:Document:Заказ:attr:Контрагент``); 0 эмбеддингов;
* **L1** — все чанки одного объекта через ``get(where=...)`` + точный косинус в numpy;
* **L2** — hybrid с ``where`` и BM25-маской по префиксу id (когда чанков больше
  ``L1_MAX_CHUNKS`` или L1 не дал результата);
* **L3** — глобальный поиск без фильтра (focus не распознан).

``focus.field`` может быть синонимом («Покупатель» → «Контрагент»): словарь
синонимов собирается из ``objects.jsonl``, потому что в metadata field-чанков
синоним не хранится.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from mcp_1c_rag import search_modes, store
from mcp_1c_rag.collections import id_prefix
from mcp_1c_rag.config import COLLECTION_METADATA, L1_MAX_CHUNKS, METADATA_OBJECTS_PATH
from mcp_1c_rag.embeddings import embed_query
from mcp_1c_rag.models import Candidate

# Код уровня → значения metadata.level, которые он может означать.
# Русские значения — текущая схема (§1.10 переводит id на ASCII-коды).
LEVEL_VALUES: Mapping[str, tuple[str, ...]] = {
    "object": ("object", "объект"),
    "attr": ("attr", "реквизит"),
    "tab": ("tab", "ТЧ"),
    "tab_attr": ("tab_attr",),
    "dim": ("dim", "измерение"),
    "res": ("res", "ресурс"),
    "form": ("form", "форма"),
    "cmd": ("cmd", "команда"),
    "enum": ("enum", "значение"),
    "module_doc": ("module_doc",),
}

_PRIORITY_LEVELS: Mapping[str, tuple[str, ...]] = {
    "high": ("high",),
    "medium": ("high", "medium"),
    "low": ("high", "medium", "low"),
}


class FocusError(ValueError):
    """focus_not_found: объект или поле не найдены в словаре метаданных."""


@dataclass(frozen=True)
class Focus:
    """Структурированный скоуп запроса: вид, объект, поле, уровень."""

    kind_tag: str = ""
    name: str = ""
    field: str = ""
    level: str = ""
    priority_floor: str = ""

    @property
    def is_empty(self) -> bool:
        return not (self.kind_tag or self.name or self.field)


@dataclass(frozen=True)
class FocusIndex:
    """Словарь объектов и синонимов полей, собранный из ``objects.jsonl``."""

    fields: Mapping[tuple[str, str], frozenset[str]]
    synonyms: Mapping[tuple[str, str], Mapping[str, frozenset[str]]]

    @property
    def available(self) -> bool:
        return bool(self.fields)

    @classmethod
    def load(cls, path: Path) -> FocusIndex:
        """Прочитать objects.jsonl; отсутствие файла даёт пустой индекс."""
        if not path.is_file():
            return cls(fields={}, synonyms={})
        fields: dict[tuple[str, str], frozenset[str]] = {}
        synonyms: dict[tuple[str, str], dict[str, frozenset[str]]] = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (str(record.get("kind", "")), str(record.get("name", "")))
                names: set[str] = set()
                syn_map: dict[str, set[str]] = {}
                for item in _record_fields(record):
                    name = str(item.get("name", ""))
                    if not name:
                        continue
                    names.add(name)
                    synonym = str(item.get("synonym", "")).strip()
                    if synonym and synonym.lower() != name.lower():
                        syn_map.setdefault(synonym.lower(), set()).add(name)
                fields[key] = frozenset(names)
                if syn_map:
                    synonyms[key] = {name: frozenset(hits) for name, hits in syn_map.items()}
        return cls(fields=fields, synonyms=synonyms)


def _record_fields(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Реквизиты объекта и реквизиты его табличных частей."""
    for group in ("attributes", "dimensions", "resources", "commands"):
        yield from record.get(group) or []
    for section in record.get("tabular_sections") or []:
        yield from section.get("attributes") or []


@lru_cache(maxsize=4)
def load_focus_index(path: str) -> FocusIndex:
    """Кэшированный индекс для процесса (ключ — путь к objects.jsonl)."""
    return FocusIndex.load(Path(path))


def resolve_focus(focus: Focus, index: FocusIndex) -> tuple[Focus, list[str]]:
    """Свести focus к каноническим именам; синоним поля разрешается здесь.

    Возвращает (focus, notes). ``notes`` фиксирует неоднозначности, чтобы
    деградация была видимой в ответе инструмента.
    """
    notes: list[str] = []
    if not index.available or not focus.name:
        return focus, notes

    matches = [
        key
        for key in index.fields
        if key[1] == focus.name and (not focus.kind_tag or key[0] == focus.kind_tag)
    ]
    if not matches:
        raise FocusError(
            f"focus_not_found: объект {focus.kind_tag or '*'}/{focus.name} отсутствует "
            "в словаре метаданных"
        )
    resolved = focus
    if not focus.kind_tag:
        if len(matches) == 1:
            resolved = replace(resolved, kind_tag=matches[0][0])
        else:
            notes.append("object_kind_ambiguous")

    if not focus.field:
        return resolved, notes

    canonical, ambiguity = _resolve_field(sorted(matches), index, focus.field)
    if canonical:
        if canonical != focus.field:
            notes.append("synonym_resolved")
        return replace(resolved, field=canonical), notes
    if ambiguity:
        notes.append("synonym_ambiguous")
        return replace(resolved, field=""), notes
    raise FocusError(
        f"focus_not_found: поле {focus.field!r} отсутствует у объекта {focus.name}"
    )


def _resolve_field(
    keys: list[tuple[str, str]], index: FocusIndex, raw_field: str
) -> tuple[str, bool]:
    """Каноническое имя поля или (пусто, True) при неоднозначном синониме."""
    for key in keys:
        if raw_field in index.fields[key]:
            return raw_field, False
    synonym = raw_field.strip().lower()
    hits: set[str] = set()
    for key in keys:
        hits.update(index.synonyms.get(key, {}).get(synonym, frozenset()))
    if len(hits) == 1:
        return next(iter(hits)), False
    return "", bool(hits)


def build_where(focus: Focus, *, priority_floor: str = "") -> dict[str, Any]:
    """Metadata-фильтр Chroma из структурированных полей focus."""
    clauses: list[dict[str, Any]] = []
    if focus.kind_tag:
        clauses.append({"kind_tag": focus.kind_tag})
    if focus.name:
        clauses.append({"name": focus.name})
    if focus.level:
        values = LEVEL_VALUES.get(focus.level, (focus.level,))
        clauses.append({"level": {"$in": list(values)}})
    floor = priority_floor or focus.priority_floor
    if floor:
        levels = _PRIORITY_LEVELS.get(floor.lower())
        if levels is None:
            raise ValueError(f"неизвестный priority_floor: {floor!r}")
        clauses.append({"priority": {"$in": list(levels)}})
    if not clauses:
        return {}
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def object_id_prefix(focus: Focus) -> str | None:
    """Префикс id объекта для BM25-маски (``metaobj:Document:Заказ:``)."""
    if not (focus.kind_tag and focus.name):
        return None
    return f"{id_prefix(COLLECTION_METADATA)}{focus.kind_tag}:{focus.name}:"


def candidate_ids(focus: Focus, *, prefix: str | None = None) -> list[str]:
    """Возможные id чанка для L0: коды уровня и их русские эквиваленты."""
    if not (focus.kind_tag and focus.name and focus.field):
        return []
    base = prefix or id_prefix(COLLECTION_METADATA)
    head = f"{base}{focus.kind_tag}:{focus.name}"
    levels = LEVEL_VALUES.get(focus.level or "attr", (focus.level or "attr",))
    return [f"{head}:{level}:{focus.field}" for level in levels]


def resolve_metadata_id(raw_id: str, collection: Any) -> str | None:
    """Канонический id чанка по legacy-/ascii-строке (id-агностичный lookup).

    Chroma хранит id как непрозрачную строку, поэтому резолв идёт по структуре
    ``metaobj:<Kind>:<Name>[:<level>[:<field>]]`` и по metadata-полям, а не по
    перебору id. Русские legacy-токены уровня и ASCII-коды принимаются
    одинаково (``LEVEL_VALUES``). Возвращает ``None`` при промахе — вызывающий
    деградирует к скоупу объекта (L1), а не к ошибке.
    """
    if not raw_id.startswith("metaobj:"):
        return None
    parts = raw_id.split(":")
    if len(parts) < 3 or not parts[1] or not parts[2]:
        return None
    kind_tag, name = parts[1], parts[2]
    clauses: list[dict[str, Any]] = [
        {"kind_tag": kind_tag},
        {"name": name},
    ]
    if len(parts) >= 4 and parts[3]:
        values = LEVEL_VALUES.get(parts[3], (parts[3],))
        clauses.append({"level": {"$in": list(values)}})
    if len(parts) >= 5 and parts[4]:
        clauses.append({"field": parts[4]})
    where = {"$and": clauses} if len(clauses) > 1 else clauses[0]
    records = store.get_records(collection, where=where, limit=1)
    return records[0]["id"] if records else None


@dataclass
class ScopedResult:
    """Результат лестницы: кандидаты + происхождение + применённый фильтр."""

    candidates: list[Candidate]
    resolved_by: str
    where: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    focus: Focus | None = None


def _to_candidate(record: dict[str, Any], score: float, source: str) -> Candidate:
    return Candidate(
        id=record["id"],
        text=record.get("text") or "",
        metadata=dict(record.get("metadata") or {}),
        score=score,
        source_scores={source: score},
    )


def _rank_by_cosine(
    query_vec: list[float], records: list[dict[str, Any]]
) -> list[Candidate]:
    """Точный косинус по сохранённым эмбеддингам (без ANN, без модели).

    Ничьи разрешаются по ``id``: порядок не должен зависеть от того, в каком
    порядке Chroma вернула строки.
    """
    matrix = np.asarray([record["embedding"] for record in records], dtype=np.float32)
    query = np.asarray(query_vec, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    query_norm = float(np.linalg.norm(query)) or 1.0
    safe = np.where(norms == 0, 1.0, norms)
    sims = (matrix @ query) / (safe * query_norm)
    order = sorted(
        range(len(records)),
        key=lambda index: (-float(sims[index]), str(records[index]["id"])),
    )
    return [
        _to_candidate(records[index], float(sims[index]), "cosine") for index in order
    ]


def scoped_search(
    query: str,
    *,
    focus: Focus | None = None,
    top_k: int = 5,
    mode: str | None = None,
    collection: str = COLLECTION_METADATA,
    context: search_modes.SearchContext | None = None,
    index: FocusIndex | None = None,
    max_l1_chunks: int = L1_MAX_CHUNKS,
) -> ScopedResult:
    """Лестница L0→L3; ``resolved_by`` показывает, какой путь сработал."""
    top_k = max(1, int(top_k))
    if focus is None or focus.is_empty:
        return ScopedResult(
            candidates=search_modes.search(
                query, top_k=top_k, mode=mode, collection=collection, context=context
            ),
            resolved_by="global",
            notes=["no_focus"],
        )

    index = index if index is not None else load_focus_index(str(METADATA_OBJECTS_PATH))
    resolved, notes = resolve_focus(focus, index)
    coll = search_modes.get_collection(collection)

    # L0: точный id.
    for chunk_id in candidate_ids(resolved):
        records = store.get_records(coll, ids=[chunk_id])
        if records:
            return ScopedResult(
                candidates=[_to_candidate(records[0], 1.0, "exact_id")],
                resolved_by="exact_id",
                notes=notes,
                focus=resolved,
            )
    if resolved.field:
        notes.append("exact_id_miss")

    if not resolved.name:
        return ScopedResult(
            candidates=search_modes.search(
                query, top_k=top_k, mode=mode, collection=collection, context=context
            ),
            resolved_by="global",
            notes=[*notes, "focus_incomplete"],
            focus=resolved,
        )

    # L1: точный косинус по чанкам объекта.
    where = build_where(resolved)
    records = store.get_records(
        coll, where=where, include_embeddings=True, limit=max_l1_chunks + 1
    )
    if 0 < len(records) <= max_l1_chunks:
        ranked = _rank_by_cosine(embed_query(query), records)
        return ScopedResult(
            candidates=ranked[:top_k],
            resolved_by="object_scope",
            where=where,
            notes=notes,
            focus=resolved,
        )
    if not records:
        notes.append("object_scope_empty")

    # L2: hybrid, ограниченный тем же скоупом (обе ветви фильтруются до фузии).
    return ScopedResult(
        candidates=search_modes.search(
            query,
            top_k=top_k,
            mode=mode,
            collection=collection,
            context=context,
            where=where,
            id_prefix=object_id_prefix(resolved),
        ),
        resolved_by="object_filtered",
        where=where,
        notes=notes,
        focus=resolved,
    )


__all__ = [
    "Focus",
    "FocusError",
    "FocusIndex",
    "LEVEL_VALUES",
    "ScopedResult",
    "build_where",
    "candidate_ids",
    "load_focus_index",
    "object_id_prefix",
    "resolve_focus",
    "resolve_metadata_id",
    "scoped_search",
]
