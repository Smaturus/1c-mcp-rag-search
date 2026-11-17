"""§3: индексация CommonModules по документации (docs/TZ_METADATA_RAG.md, §3)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import parse_config_xml as pcx  # noqa: E402


def test_module_body_path() -> None:
    p = Path("CommonModules/ИмяМодуля.xml")
    assert pcx.module_body_path(p) == Path("CommonModules/ИмяМодуля/Ext/Module.bsl")


def test_extract_doc_directives() -> None:
    text = "// обычный комментарий\n# doc: Первое описание\n# doc:Второе\nПроцедура А()\n"
    assert pcx.extract_doc_directives(text) == ["Первое описание", "Второе"]


def test_extract_header_comment_stops_at_code() -> None:
    text = "// Шапка модуля\n// вторая строка\n\nПроцедура А()\n// это уже код-комментарий\n"
    assert pcx.extract_header_comment(text) == ["Шапка модуля", "вторая строка"]


def test_module_doc_prefers_directives_over_header() -> None:
    text = "// Шапка (не должна попасть)\n# doc: Описание из директивы\nПроцедура А()\n"
    assert pcx.module_doc("", text) == "Описание из директивы"


def test_module_doc_composes_comment_and_header() -> None:
    text = "// Шапка\nПроцедура А()\n"
    assert pcx.module_doc("Комментарий свойств", text) == "Комментарий свойств Шапка"


def test_should_index_module_threshold() -> None:
    assert pcx.should_index_module("x" * 201, "") is True
    assert pcx.should_index_module("x" * 200, "") is False
    assert pcx.should_index_module("", "// " + "y" * 210) is True


def test_count_module_members() -> None:
    text = "Процедура А()\nПроцедура Б() Экспорт\nФункция В() Экспорт\nПроцедура Г()\n"
    assert pcx.count_module_members(text) == (4, 2)


def test_build_module_doc_chunk() -> None:
    record = {
        "kind": "CommonModule",
        "kind_ru": "ОбщийМодуль",
        "name": "МойМодуль",
        "synonym": "Модуль",
        "module_text": "Процедура А() Экспорт\n",
        "module_doc": "Описание модуля.",
    }
    chunk = pcx.build_module_doc_chunk(record)
    assert chunk["id"] == "metaobj:CommonModule:МойМодуль:module_doc"
    assert chunk["metadata"]["level"] == "module_doc"
    assert chunk["metadata"]["priority"] == "high"
    assert "ОбщийМодуль · МойМодуль (Модуль)" in chunk["text"]
    assert "Назначение: Описание модуля." in chunk["text"]
    assert "Процедур: 1 · Экспортных: 1" in chunk["text"]
