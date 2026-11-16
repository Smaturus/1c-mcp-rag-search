"""§1: приоритет, ASCII-id, интеграция normalize_type_hint (TZ §1, §2)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import parse_config_xml as pcx  # noqa: E402
from mcp_1c_rag.type_hints import normalize_type_hint  # noqa: E402


def test_normalize_type_hint_defined_type_with_mixed_refs() -> None:
    """DefinedType не вытесняет конкретную ссылку; примитив вытесняется при лимите."""
    hint = normalize_type_hint(
        [
            "cfg:DefinedType.ЛюбаяСсылка",
            "xs:string",
            "cfg:CatalogRef.Контрагенты",
            "cfg:DocumentRef.Заказ",
        ],
        max_items=3,
    )
    assert hint == (
        "CatalogRef.Контрагенты, DocumentRef.Заказ, DefinedType.ЛюбаяСсылка (+1)"
    )


def test_chunk_id_ascii_levels_keep_names() -> None:
    """ASCII-коды уровней; kind/name не транслитерируются (exact-id L0)."""
    assert pcx.chunk_id("Document", "Заказ", "attr", "Контрагент") == (
        "metaobj:Document:Заказ:attr:Контрагент"
    )
    assert pcx.chunk_id("Document", "Заказ", "tab_attr", "Номенклатура", "Товары") == (
        "metaobj:Document:Заказ:tab_attr:Товары:Номенклатура"
    )
    assert pcx.chunk_id("Document", "Заказ") == "metaobj:Document:Заказ"


def test_priority_rules() -> None:
    assert pcx.assign_priority("измерение", [], "InformationRegister") == "high"
    assert pcx.assign_priority("ресурс", ["xs:decimal"], "AccumulationRegister") == "high"
    assert pcx.assign_priority(
        "реквизит", ["cfg:CatalogRef.Контрагенты"], "Catalog"
    ) == "high"
    assert pcx.assign_priority(
        "реквизит", ["xs:string"], "Catalog", has_context=False
    ) == "medium"
    assert pcx.assign_priority("реквизит", [], "Catalog", has_context=False) == "low"
    assert pcx.assign_priority("команда", [], "Catalog") == "low"
    assert pcx.assign_priority("object", [], "Document") == "high"
    assert pcx.assign_priority("object", [], "CommonModule") == "medium"


def _record() -> dict:
    return {
        "kind": "Document",
        "kind_ru": "Документ",
        "name": "Заказ",
        "synonym": "Заказ клиента",
        "comment": "Оформление заказа.",
        "attributes": [
            {
                "name": "Контрагент",
                "synonym": "Покупатель",
                "comment": "",
                "types": ["cfg:CatalogRef.Контрагенты"],
            },
            {"name": "Сумма", "synonym": "", "comment": "", "types": ["xs:decimal"]},
        ],
        "tabular_sections": [
            {
                "name": "Товары",
                "synonym": "",
                "comment": "",
                "attributes": [
                    {
                        "name": "Номенклатура",
                        "synonym": "Товар",
                        "comment": "",
                        "types": ["cfg:CatalogRef.Номенклатура"],
                    }
                ],
            }
        ],
        "dimensions": [],
        "resources": [],
        "forms": [{"name": "ФормаДокумента", "type": "Managed"}],
        "commands": [],
        "enum_values": [],
        "source_file": "Document/Заказ.xml",
    }


def test_build_chunks_v2_summary_types_and_priority() -> None:
    chunks = pcx.build_chunks(_record())
    by_level = {c["metadata"]["level"]: c for c in chunks}

    summary = by_level["object"]
    assert "Реквизиты (2):" in summary["text"]
    assert "Контрагент (CatalogRef.Контрагенты)" in summary["text"]
    assert "Сумма (Number)" in summary["text"]
    assert "Товары [Номенклатура (CatalogRef.Номенклатура)]" in summary["text"]
    assert "Форм: 1" in summary["text"]
    assert summary["metadata"]["priority"] == "high"

    attrs = {c["metadata"]["field"]: c for c in chunks if c["metadata"]["level"] == "attr"}
    attr = attrs["Контрагент"]
    assert attr["id"] == "metaobj:Document:Заказ:attr:Контрагент"
    assert attr["metadata"]["level_ru"] == "реквизит"
    assert attr["metadata"]["priority"] == "high"
    assert "Родитель: Документ Заказ" in attr["text"]
    assert "тип: CatalogRef.Контрагенты" in attr["text"]

    tab = by_level["tab"]
    assert "Реквизиты ТЧ: Номенклатура (CatalogRef.Номенклатура)" in tab["text"]

    tab_attrs = {
        c["metadata"]["field"]: c
        for c in chunks
        if c["metadata"]["level"] == "tab_attr"
    }
    tab_attr = tab_attrs["Номенклатура"]
    assert tab_attr["id"] == "metaobj:Document:Заказ:tab_attr:Товары:Номенклатура"
    assert tab_attr["metadata"]["priority"] == "high"
