"""Нормализация и ранжирование типов реквизитов 1С для текстов чанков.

Типы в XML-выгрузке приходят в виде ``xs:decimal``, ``cfg:CatalogRef.Контрагенты``,
``v8:Null``. При обрезке до N элементов ссылочные типы не должны теряться, а сама
потеря обязана быть видимой (``(+N)``) — см. docs/TZ_METADATA_RAG.md, §2.

Инварианты:

* префиксы ``cfg:``/``xs:``/``v8:``/``v8ui:``/``app:`` снимаются;
* объектные типы (``DocumentObject.X``) сворачиваются к ссылочным (``DocumentRef.X``);
* порядок: ссылки → объектные → табличные → примитивы, внутри ранга — по имени;
* внутри ссылок: конкретные (`CatalogRef.X`) раньше абстрактных (`AnyRef`,
  `DefinedType.X`), чтобы алиас не вытеснил реальную ветку метаданных;
* ``v8:Null`` не считается содержательным типом;
* ссылочный тип при ``max_items >= 1`` не отбрасывается никогда: он попадает
  в голову списка за счёт ранга, а не за счёт отдельной ветки кода.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

NO_TYPE_HINT: Final = "—"

_PREFIX: Final = re.compile(r"^(?:cfg|xs|v8|v8ui|app):")

_PRIMITIVES: Final[dict[str, str]] = {
    "string": "String",
    "decimal": "Number",
    "boolean": "Boolean",
    "dateTime": "Date",
    "binary": "BinaryData",
    "time": "Time",
    "anyURI": "AnyURI",
}

# Объектный тип -> ссылочный тип той же сущности.
_OBJECT_TO_REF: Final[dict[str, str]] = {
    "CatalogObject": "CatalogRef",
    "DocumentObject": "DocumentRef",
    "ExchangePlanObject": "ExchangePlanRef",
    "ChartOfAccountsObject": "ChartOfAccountsRef",
    "ChartOfCharacteristicTypesObject": "ChartOfCharacteristicTypesRef",
    "ChartOfCalculationTypesObject": "ChartOfCalculationTypesRef",
    "BusinessProcessObject": "BusinessProcessRef",
    "TaskObject": "TaskRef",
    "InformationRegisterRecordSet": "InformationRegisterRef",
}

REF_HEADS: Final[frozenset[str]] = frozenset(
    {
        "CatalogRef",
        "DocumentRef",
        "EnumRef",
        "ExchangePlanRef",
        "ChartOfAccountsRef",
        "ChartOfCharacteristicTypesRef",
        "ChartOfCalculationTypesRef",
        "BusinessProcessRef",
        "TaskRef",
        "InformationRegisterRef",
        "AccumulationRegisterRef",
        "AccountingRegisterRef",
        "CalculationRegisterRef",
        "DocumentJournalRef",
        "SequenceRef",
        "AnyRef",
        "DefinedType",
    }
)

VALUE_HEADS: Final[frozenset[str]] = frozenset(
    {
        "ValueTable",
        "ValueTree",
        "ValueStorage",
        "ValueList",
        "Structure",
        "FixedStructure",
        "Array",
        "FixedArray",
    }
)

# Ссылки без конкретного получателя: DefinedType — алиас на другую ветку
# метаданных, AnyRef — «любая ссылка». Показываются после конкретных ссылок:
# для вопроса «что можно положить в поле» CatalogRef.Банки информативнее.
ABSTRACT_REF_HEADS: Final[frozenset[str]] = frozenset({"AnyRef", "DefinedType"})

# Тип без собственной семантики: ValType.Null в 1С означает «не задано».
_SKIP: Final[frozenset[str]] = frozenset({"Null"})

FAMILY_REF: Final = 0
FAMILY_OBJECT: Final = 1
FAMILY_VALUE: Final = 2
FAMILY_PRIMITIVE: Final = 3

FAMILY_NAMES: Final[dict[int, str]] = {
    FAMILY_REF: "ref",
    FAMILY_OBJECT: "object",
    FAMILY_VALUE: "value",
    FAMILY_PRIMITIVE: "primitive",
}


def _canonical(raw: str) -> str:
    """Снять префикс и свернуть объектный тип к ссылочному."""
    value = _PREFIX.sub("", (raw or "").strip())
    if not value:
        return ""
    head, _, tail = value.partition(".")
    mapped = _OBJECT_TO_REF.get(head)
    if mapped:
        return f"{mapped}.{tail}" if tail else mapped
    if not tail:
        return _PRIMITIVES.get(value, value)
    return value


def _family(canonical: str) -> int:
    """Ранг семейства типа: чем меньше, тем важнее для подсказки."""
    head, _, tail = canonical.partition(".")
    if head in REF_HEADS:
        return FAMILY_REF
    if head in VALUE_HEADS:
        return FAMILY_VALUE
    if tail:
        # Составной тип с неизвестной головой (ReportObject, AnyObject…):
        # доменная сущность, но не ссылка.
        return FAMILY_OBJECT
    return FAMILY_PRIMITIVE


def _subrank(family: int, canonical: str) -> int:
    """Подранг внутри семейства: конкретная ссылка раньше абстрактной."""
    if family == FAMILY_REF and canonical.partition(".")[0] in ABSTRACT_REF_HEADS:
        return 1
    return 0


def _ordered_types(types: Sequence[str]) -> list[tuple[int, int, str]]:
    """Уникальные канонические типы в порядке приоритета (семейство, подранг, имя)."""
    ordered: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for raw in types:
        canonical = _canonical(raw)
        if not canonical or canonical in seen or canonical in _SKIP:
            continue
        seen.add(canonical)
        family = _family(canonical)
        ordered.append((family, _subrank(family, canonical), canonical))
    ordered.sort()
    return ordered


def normalize_type_hint(
    types: Sequence[str],
    max_items: int = 4,
    *,
    sep: str = ", ",
) -> str:
    """Строка типов для чанка: ссылки первыми, обрезка с маркером ``(+N)``.

    >>> normalize_type_hint(["xs:string", "cfg:CatalogRef.Контрагенты"])
    'CatalogRef.Контрагенты, String'
    >>> normalize_type_hint(["xs:decimal"])
    'Number'
    >>> normalize_type_hint([])
    '—'
    """
    if max_items < 1:
        raise ValueError("max_items must be >= 1")
    ordered = _ordered_types(types)
    if not ordered:
        return NO_TYPE_HINT
    head = ordered[:max_items]
    dropped = len(ordered) - len(head)
    text = sep.join(item[2] for item in head)
    return f"{text} (+{dropped})" if dropped else text


def type_family(types: Sequence[str]) -> str:
    """Доминирующее семейство типов: ``ref|object|value|primitive|none``.

    Нужно для ``priority`` чанка (docs/TZ_METADATA_RAG.md, §1.5): ссылочный
    реквизит поднимается в ``high``.
    """
    ordered = _ordered_types(types)
    return FAMILY_NAMES[ordered[0][0]] if ordered else "none"


__all__ = [
    "FAMILY_NAMES",
    "NO_TYPE_HINT",
    "REF_HEADS",
    "VALUE_HEADS",
    "normalize_type_hint",
    "type_family",
]
