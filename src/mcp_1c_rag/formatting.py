"""Текстовое представление кандидатов поиска (presentation-слой).

Только ``Candidate`` и сборка URI (``uris``, stdlib). Без Chroma, BM25 и MCP SDK.
"""

from __future__ import annotations

from collections.abc import Sequence

from mcp_1c_rag import uris
from mcp_1c_rag.models import Candidate

# Человеческие подписи путей разрешения (scoped retrieval, §4 ТЗ).
_RESOLVED_BY = {
    "exact_id": "точное совпадение по id чанка",
    "object_scope": "точный косинус внутри объекта",
    "object_filtered": "hybrid с фильтром по объекту",
    "global": "глобальный поиск без фильтра",
}

_NOTE_LABELS = {
    "no_focus": "focus не задан",
    "focus_incomplete": "в focus нет имени объекта",
    "object_kind_ambiguous": "имя объекта встречается в нескольких видах",
    "exact_id_miss": "точный id не найден, переход к скоупу объекта",
    "synonym_resolved": "синоним поля разрешён в каноническое имя",
    "synonym_ambiguous": "синоним неоднозначен, точный путь отключён",
    "object_scope_empty": "в объекте нет чанков под фильтр",
}


def format_scope_header(
    *,
    resolved_by: str,
    focus_label: str = "",
    notes: Sequence[str] = (),
) -> str:
    """Строка происхождения результата: какой уровень лестницы сработал и почему."""
    path = _RESOLVED_BY.get(resolved_by, resolved_by)
    header = f"Скоуп: {focus_label} — {path}" if focus_label else f"Скоуп: {path}"
    if notes:
        labels = ", ".join(_NOTE_LABELS.get(note, note) for note in notes)
        header += f"\nЗаметки: {labels}"
    return header


def format_candidates(candidates: list[Candidate]) -> str:
    """Текстовый вывод кандидатов для MCP-тула."""
    if not candidates:
        return "Ничего не найдено. Проверьте индекс и BM25-индекс (scripts/build_bm25.py)."
    blocks: list[str] = []
    for i, c in enumerate(candidates, start=1):
        meta = c.metadata or {}
        header = (
            f"[{i}] source={meta.get('source', '?')} "
            f"chunk={meta.get('chunk_index', '?')} score={c.score:.4f}"
        )
        extra = {k: round(v, 4) for k, v in c.source_scores.items() if k != "score"}
        if extra:
            header += " " + " ".join(f"{k}={v}" for k, v in extra.items())
        uri = (
            uris.metadata_uri(meta)
            if c.id.startswith("metaobj:")
            else uris.bsl_uri(str(meta.get("source", "")))
        )
        if uri:
            header += f"\nuri={uri}"
        blocks.append(header + "\n" + (c.text or ""))
    return "\n\n---\n\n".join(blocks)


__all__ = ["format_candidates", "format_scope_header"]
