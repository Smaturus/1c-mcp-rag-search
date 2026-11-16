"""Тесты нормализации типов реквизитов (docs/TZ_METADATA_RAG.md, §2)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcp_1c_rag.type_hints import (  # noqa: E402
    NO_TYPE_HINT,
    normalize_type_hint,
    type_family,
)


def test_ref_goes_before_primitive() -> None:
    assert (
        normalize_type_hint(["xs:string", "cfg:CatalogRef.Контрагенты"])
        == "CatalogRef.Контрагенты, String"
    )


def test_primitives_are_mapped_and_sorted_without_null() -> None:
    hint = normalize_type_hint(["xs:decimal", "xs:string", "xs:boolean", "xs:dateTime", "v8:Null"])
    assert hint == "Boolean, Date, Number, String"


def test_null_only_means_no_type() -> None:
    assert normalize_type_hint(["v8:Null"]) == NO_TYPE_HINT
    assert normalize_type_hint(["Null", "  "]) == NO_TYPE_HINT


def test_empty_input_means_no_type() -> None:
    assert normalize_type_hint([]) == NO_TYPE_HINT
    assert NO_TYPE_HINT == "—"


def test_truncation_marks_dropped_count() -> None:
    refs = [f"cfg:CatalogRef.Ref{i}" for i in range(4)]
    assert (
        normalize_type_hint(refs)
        == "CatalogRef.Ref0, CatalogRef.Ref1, CatalogRef.Ref2, CatalogRef.Ref3"
    )
    six = [f"cfg:DocumentRef.Doc{i}" for i in range(6)]
    hint = normalize_type_hint(six)
    assert hint.endswith(" (+2)")
    assert "DocumentRef.Doc4" not in hint


def test_wide_composite_keeps_four_and_reports_tail() -> None:
    # Поле вида AnyRef/DataProcessor: 133 типа в исходном дампе.
    types = [f"cfg:CatalogRef.R{i:03d}" for i in range(133)]
    hint = normalize_type_hint(types)
    assert hint.count(",") == 3
    assert hint.endswith("(+129)")


def test_ref_survives_max_items_one() -> None:
    hint = normalize_type_hint(["xs:decimal", "cfg:CatalogRef.Валюты"], max_items=1)
    assert hint == "CatalogRef.Валюты (+1)"


def test_ref_is_never_crowded_out_by_primitives_order() -> None:
    # Примитивы идут первыми во входе, но ранг ссылки ниже.
    types = ["xs:string", "xs:decimal", "cfg:CatalogRef.Склады", "v8:ValueStorage"]
    assert normalize_type_hint(types) == "CatalogRef.Склады, ValueStorage, Number, String"


def test_object_type_collapses_to_ref() -> None:
    assert normalize_type_hint(["DocumentObject.Заказ"]) == "DocumentRef.Заказ"
    assert normalize_type_hint(["cfg:CatalogObject.Товары"]) == "CatalogRef.Товары"


def test_concrete_ref_wins_over_abstract_ref() -> None:
    # DefinedType — алиас на другую ветку метаданных, но конкретная ссылка
    # информативнее при обрезке.
    hint = normalize_type_hint(
        ["cfg:DefinedType.БанковскиеСчета", "cfg:CatalogRef.Банки"], max_items=1
    )
    assert hint == "CatalogRef.Банки (+1)"
    both = normalize_type_hint(["cfg:AnyRef", "cfg:CatalogRef.Склады"])
    assert both == "CatalogRef.Склады, AnyRef"


def test_defined_type_still_counts_as_ref_family() -> None:
    assert normalize_type_hint(["cfg:DefinedType.ЛюбаяСсылка", "xs:string"]) == (
        "DefinedType.ЛюбаяСсылка, String"
    )
    assert type_family(["cfg:DefinedType.ЛюбаяСсылка"]) == "ref"
    assert type_family(["cfg:AnyRef"]) == "ref"


def test_duplicates_are_removed_after_normalization() -> None:
    assert normalize_type_hint(["xs:string", "String", "string"]) == "String"


def test_strip_all_known_prefixes() -> None:
    hint = normalize_type_hint(["v8ui:ValueTable", "app:Array", "cfg:EnumRef.Статусы"])
    assert hint == "EnumRef.Статусы, Array, ValueTable"
    for prefix in ("xs:", "cfg:", "v8:", "v8ui:", "app:"):
        assert prefix not in hint


def test_custom_separator() -> None:
    assert normalize_type_hint(["xs:string", "xs:boolean"], sep="; ") == "Boolean; String"


def test_invalid_max_items_raises() -> None:
    with pytest.raises(ValueError, match="max_items"):
        normalize_type_hint(["xs:string"], max_items=0)


def test_order_is_independent_of_input_permutation() -> None:
    types = [
        "xs:string",
        "cfg:CatalogRef.Контрагенты",
        "v8:ValueStorage",
        "xs:decimal",
        "v8:Null",
    ]
    expected = normalize_type_hint(types)
    assert normalize_type_hint(list(reversed(types))) == expected
    assert normalize_type_hint(sorted(types)) == expected


def test_type_family_reports_dominant_family() -> None:
    assert type_family(["cfg:CatalogRef.Контрагенты", "xs:string"]) == "ref"
    assert type_family(["cfg:DefinedType.ЛюбаяСсылка"]) == "ref"
    assert type_family(["v8:ValueTable"]) == "value"
    assert type_family(["ReportObject.Отчет"]) == "object"
    assert type_family(["xs:string", "xs:decimal"]) == "primitive"
    assert type_family([]) == "none"
    assert type_family(["v8:Null"]) == "none"
