"""Parse a 1C XML configuration dump into structured metadata and search chunks.

Input: directory produced by "Выгрузить конфигурацию в файлы" (XML dump):
    <Root>/Documents/<Name>.xml, <Root>/Catalogs/<Name>.xml, ...

Output (all local, the dump is confidential — never commit):
    data/metadata_xml/objects.jsonl   — one record per metadata object
    data/metadata_xml/chunks.jsonl    — searchable chunks (object/attribute/form/...)
    data/metadata_xml/stats.json      — coverage counters
    data/lexicon/names.json       — identifier -> object/kind for the router

Usage:
    python scripts/parse_config_xml.py --root "<path to configuration dump>"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as etree  # stdlib: no extra dependency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcp_1c_rag.chunking import read_text_file  # noqa: E402
from mcp_1c_rag.type_hints import normalize_type_hint, type_family  # noqa: E402

OUT_DIR = ROOT / "data" / "metadata_xml"
LEXICON = ROOT / "data" / "lexicon" / "names.json"

OBJECT_KINDS = {
    "Document": "Документ",
    "Catalog": "Справочник",
    "DataProcessor": "Обработка",
    "Report": "Отчёт",
    "CommonModule": "ОбщийМодуль",
    "AccumulationRegister": "РегистрНакопления",
    "InformationRegister": "РегистрСведений",
    "AccountingRegister": "РегистрБухгалтерии",
    "ChartOfAccounts": "ПланСчетов",
    "ChartOfCharacteristicTypes": "ПланВидовХарактеристик",
    "ChartOfCalculationTypes": "ПланВидовРасчета",
    "Enum": "Перечисление",
    "Constant": "Константа",
    "CommonForm": "ОбщаяФорма",
    "BusinessProcess": "БизнесПроцесс",
    "DocumentJournal": "ЖурналДокументов",
    "CommonCommand": "ОбщаяКоманда",
    "DefinedType": "ОпределяемыйТип",
    "DocumentNumerator": "НумераторДокументов",
    "CommandGroup": "ГруппаКоманд",
    "CommonTemplate": "ОбщийМакет",
    "CommonPicture": "ОбщаяКартинка",
    "SessionParameter": "ПараметрСеанса",
    "FilterCriterion": "КритерийОтбора",
    "Sequence": "Последовательность",
    "WebService": "WebСервис",
    "HTTPService": "HTTPСервис",
    "XDTOPackage": "ПакетXDTO",
}


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _find(element: Any, name: str) -> Any:
    if element is None:
        return None
    for child in element:
        if _local(child.tag) == name:
            return child
    return None


def _findall(element: Any, name: str) -> list[Any]:
    if element is None:
        return []
    return [child for child in element if _local(child.tag) == name]


def _text(element: Any) -> str:
    return (element.text or "").strip() if element is not None else ""


def _synonym(element: Any) -> str:
    synonym = _find(element, "Synonym")
    if synonym is None:
        return ""
    for item in _findall(synonym, "item"):
        lang = _text(_find(item, "lang"))
        if lang == "ru":
            return _text(_find(item, "content"))
    return ""


def _types(properties: Any) -> list[str]:
    type_element = _find(properties, "Type")
    if type_element is None:
        return []
    found: list[str] = []
    for element in type_element.iter():
        if _local(element.tag) == "Type":
            value = (element.text or "").strip()
            if value:
                found.append(value.replace("cfg:", ""))
    return sorted(set(found))


def _field(entry: Any) -> dict[str, Any]:
    props = _find(entry, "Properties")
    name = _text(_find(props, "Name")) or _text(_find(props, "Name"))
    return {
        "name": name,
        "synonym": _synonym(props) if props is not None else "",
        "comment": _text(_find(props, "Comment")) if props is not None else "",
        "types": _types(props) if props is not None else [],
    }


def parse_object(xml_path: Path) -> dict[str, Any] | None:
    try:
        tree = etree.parse(str(xml_path))
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] {xml_path.name}: {exc}")
        return None
    root = tree.getroot()
    children = [_local(child.tag) for child in root]
    kind_tag = next((tag for tag in children if tag != "InternalInfo"), None)
    if not kind_tag:
        return None
    obj = next(child for child in root if _local(child.tag) == kind_tag)
    props = _find(obj, "Properties")
    if props is None:
        return None
    name = _text(_find(props, "Name"))
    if not name:
        return None
    child_objects = _find(obj, "ChildObjects")

    attributes: list[dict[str, Any]] = []
    tabular: list[dict[str, Any]] = []
    forms: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    dimensions: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    enum_values: list[str] = []
    if child_objects is not None:
        for entry in child_objects:
            tag = _local(entry.tag)
            props = _find(entry, "Properties")
            if tag == "Attribute":
                attributes.append(_field(entry))
            elif tag == "TabularSection":
                section = _field(entry)
                # Реквизиты ТЧ лежат под TabularSection/ChildObjects/Attribute,
                # а не прямыми детьми <TabularSection>.
                section_child_objects = _find(entry, "ChildObjects")
                section["attributes"] = [
                    _field(item) for item in _findall(section_child_objects, "Attribute")
                ]
                tabular.append(section)
            elif tag == "Form":
                forms.append(
                    {
                        # Имя формы — текст самого элемента <Form>Имя</Form>.
                        "name": _text(entry) or _text(_find(props, "Name")),
                        "type": _text(_find(props, "FormType")) or "Managed",
                    }
                )
            elif tag == "Command":
                commands.append(_field(entry))
            elif tag == "Dimension":
                dimensions.append(_field(entry))
            elif tag == "Resource":
                resources.append(_field(entry))
            elif tag == "EnumValue":
                value_name = _text(_find(props, "Name"))
                if value_name:
                    enum_values.append(value_name)

    record: dict[str, Any] = {
        "kind": kind_tag,
        "kind_ru": OBJECT_KINDS.get(kind_tag, kind_tag),
        "name": name,
        "synonym": _synonym(props),
        "comment": _text(_find(props, "Comment")),
        "attributes": attributes,
        "tabular_sections": tabular,
        "forms": forms,
        "commands": commands,
        "dimensions": dimensions,
        "resources": resources,
        "enum_values": enum_values,
        "source_file": str(xml_path.name),
    }
    if kind_tag == "CommonModule":
        body_path = module_body_path(xml_path)
        module_text = read_text_file(body_path) if body_path.is_file() else ""
        record["module_text"] = module_text
        record["module_doc"] = module_doc(record["comment"], module_text)
        record["module_doc_chars"] = len(record["module_doc"])
    return record


# Коды уровней в id чанка (ASCII); русская метка — в metadata.level_ru.
_LEVEL_CODES = {
    "реквизит": "attr",
    "ТЧ": "tab",
    "измерение": "dim",
    "ресурс": "res",
    "форма": "form",
    "команда": "cmd",
    "значение": "enum",
}
_SUMMARY_HEAD = 8
_TAB_HEAD = 2
_CORE_KINDS = frozenset({"Document", "Catalog", "AccumulationRegister", "InformationRegister"})


COMMON_MODULE_DOC_THRESHOLD = 200
_DOC_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*doc:[ \t]*(?P<body>.+)$", re.MULTILINE)
_LINE_COMMENT = re.compile(r"^[ \t]*//[ \t]?(?P<body>.*)$")
_MEMBER_LINE = re.compile(r"^\s*(Процедура|Функция)\s+[A-Za-zА-Яа-я_][\w]*")


def module_body_path(xml_path: Path) -> Path:
    """Путь к Module.bsl для <Root>/CommonModules/<Name>.xml."""
    return xml_path.with_suffix("") / "Ext" / "Module.bsl"


def extract_doc_directives(module_text: str) -> list[str]:
    """Строки ``# doc: …`` из тела модуля."""
    return [m.group("body").strip() for m in _DOC_DIRECTIVE.finditer(module_text)]


def extract_header_comment(module_text: str, max_lines: int = 80) -> list[str]:
    """Первый непрерывный блок ``//``-комментариев в начале модуля."""
    collected: list[str] = []
    for line in module_text.splitlines()[:max_lines]:
        stripped = line.strip()
        if not stripped:
            if collected:
                break
            continue
        match = _LINE_COMMENT.match(stripped)
        if not match:
            break
        collected.append(match.group("body").strip())
    return collected


def module_doc(properties_comment: str, module_text: str) -> str:
    """Склеенная документация модуля: <Comment> + ``# doc:`` + шапка."""
    parts: list[str] = []
    if properties_comment.strip():
        parts.append(properties_comment.strip())
    directives = extract_doc_directives(module_text)
    parts.extend(directives)
    if not directives:
        parts.extend(extract_header_comment(module_text))
    return " ".join(part for part in parts if part)


def should_index_module(
    properties_comment: str,
    module_text: str,
    *,
    threshold: int = COMMON_MODULE_DOC_THRESHOLD,
) -> bool:
    """Индексировать общий модуль, если суммарной документации > threshold символов."""
    return len(module_doc(properties_comment, module_text)) > threshold


def count_module_members(module_text: str) -> tuple[int, int]:
    """Число процедур/функций и экспортных среди них."""
    procedures = 0
    exported = 0
    for line in module_text.splitlines():
        stripped = line.strip()
        if _MEMBER_LINE.match(stripped):
            procedures += 1
            if "Экспорт" in stripped:
                exported += 1
    return procedures, exported


def build_module_doc_chunk(record: dict[str, Any]) -> dict[str, Any]:
    """Чанк документированного общего модуля (level=module_doc, priority=high)."""
    procedures, exported = count_module_members(record.get("module_text", ""))
    head = f"ОбщийМодуль · {record['name']}"
    if record["synonym"]:
        head += f" ({record['synonym']})"
    lines = [
        head,
        f"Назначение: {record.get('module_doc', '')[:600]}",
        f"Процедур: {procedures} · Экспортных: {exported}",
    ]
    return {
        "id": f"metaobj:{record['kind']}:{record['name']}:module_doc",
        "text": "\n".join(lines),
        "metadata": {
            "kind": record["kind_ru"],
            "kind_tag": record["kind"],
            "name": record["name"],
            "level": "module_doc",
            "level_ru": "module_doc",
            "priority": "high",
            "type_family": "none",
            "source": f"{record['kind']}/{record['name']}.xml",
        },
    }


def assign_priority(
    level: str,
    types: list[str],
    kind_tag: str,
    *,
    has_context: bool = False,
    is_module_doc: bool = False,
) -> str:
    """Приоритет чанка: high | medium | low (docs/TZ_METADATA_RAG.md, §1.5).

    Измерения/ресурсы регистров и ссылочные реквизиты — high; команды и значения
    перечислений — low; остальное — medium (без типа и контекста — low).
    """
    if is_module_doc:
        return "high"
    if level in {"измерение", "ресурс"}:
        return "high"
    if type_family(types) == "ref":
        return "high"
    if level == "object":
        return "high" if kind_tag in _CORE_KINDS else "medium"
    if level in {"команда", "значение"}:
        return "low"
    return "medium" if (has_context or types) else "low"


def chunk_id(kind: str, name: str, code: str = "", field: str = "", section: str = "") -> str:
    """ASCII-id чанка: ``metaobj:<Kind>:<Name>[:<code>[:<section>[:<field>]]]``.

    ``kind``/``name`` не транслитерируются — это исходные идентификаторы, по
    которым строится exact-id L0 (§4); ASCII-кодируются только токены уровня.
    """
    parts = [f"metaobj:{kind}:{name}"]
    if code:
        parts.append(code)
    if section:
        parts.append(section)
    if field:
        parts.append(field)
    return ":".join(parts)


def build_chunks(record: dict[str, Any]) -> list[dict[str, Any]]:
    kind_tag = record["kind"]
    kind_ru = record["kind_ru"]
    name = record["name"]

    def _label(entry: dict[str, Any]) -> str:
        hint = normalize_type_hint(entry["types"])
        return f"{entry['name']} ({hint})" if hint != "—" else str(entry["name"])

    def _collapse(items: list[str], head: int) -> str:
        text = ", ".join(items[:head])
        if len(items) > head:
            text += f" … (+{len(items) - head})"
        return text

    summary: list[str] = []
    head = f"{kind_ru} · {name}"
    if record["synonym"]:
        head += f" ({record['synonym']})"
    summary.append(head)
    if record["comment"]:
        summary.append(f"Назначение: {record['comment'][:200]}")
    if record["attributes"]:
        summary.append(
            f"Реквизиты ({len(record['attributes'])}): "
            + _collapse([_label(a) for a in record["attributes"]], _SUMMARY_HEAD)
        )
    tabs: list[str] = []
    for section in record["tabular_sections"]:
        inner = section.get("attributes", [])
        tabs.append(
            f"{section['name']} [{_collapse([_label(a) for a in inner], _TAB_HEAD)}]"
            if inner
            else str(section["name"])
        )
    if tabs:
        summary.append(f"ТЧ ({len(tabs)}): " + _collapse(tabs, _SUMMARY_HEAD))
    if record["dimensions"]:
        summary.append(
            f"Измерения ({len(record['dimensions'])}): "
            + _collapse([_label(d) for d in record["dimensions"]], _SUMMARY_HEAD)
        )
    if record["resources"]:
        summary.append(
            f"Ресурсы ({len(record['resources'])}): "
            + _collapse([_label(r) for r in record["resources"]], _SUMMARY_HEAD)
        )
    if record["enum_values"]:
        summary.append(
            f"Значения ({len(record['enum_values'])}): "
            + _collapse(record["enum_values"], _SUMMARY_HEAD)
        )
    counts: list[str] = []
    if record["forms"]:
        counts.append(f"Форм: {len(record['forms'])}")
    if record["commands"]:
        counts.append(f"Команд: {len(record['commands'])}")
    if counts:
        summary.append(" · ".join(counts))

    summary_text = "\n".join(summary)
    if len(summary_text) > 1400:
        summary_text = summary_text[:1400]
    chunks: list[dict[str, Any]] = [
        {
            "id": chunk_id(kind_tag, name),
            "text": summary_text,
            "metadata": {
                "kind": kind_ru,
                "kind_tag": kind_tag,
                "name": name,
                "synonym": record["synonym"],
                "level": "object",
                "level_ru": "объект",
                "priority": assign_priority("object", [], kind_tag),
                "source": f"{record['kind']}/{record['name']}.xml",
            },
        }
    ]

    def _field_meta(
        level: str,
        field: str,
        synonym: str,
        comment: str,
        types: list[str],
        *,
        code: str,
        section: str = "",
    ) -> None:
        if not field:
            return
        hint = normalize_type_hint(types)
        line = f"{kind_ru} {name} · {level} {field}"
        if synonym:
            line += f" ({synonym})"
        if hint != "—":
            line += f" · тип: {hint}"
        line += f"\nРодитель: {kind_ru} {name}"
        if comment:
            line += f"\nКомментарий: {comment}"
        chunks.append(
            {
                "id": chunk_id(kind_tag, name, code, field, section),
                "text": line,
                "metadata": {
                    "kind": kind_ru,
                    "kind_tag": kind_tag,
                    "name": name,
                    "level": code,
                    "level_ru": level,
                    "field": field,
                    "synonym": synonym,
                    "type_family": type_family(types),
                    "priority": assign_priority(
                        level, types, kind_tag, has_context=bool(synonym or comment)
                    ),
                    "source": f"{record['kind']}/{record['name']}.xml",
                },
            }
        )

    for attribute in record["attributes"]:
        _field_meta(
            "реквизит", attribute["name"], attribute["synonym"], attribute["comment"],
            attribute["types"], code="attr",
        )
    for section in record["tabular_sections"]:
        sname = section["name"]
        if not sname:
            continue
        inner = section.get("attributes", [])
        line = f"{kind_ru} {name} · ТЧ {sname}"
        if section["synonym"]:
            line += f" ({section['synonym']})"
        line += f"\nРодитель: {kind_ru} {name}"
        if inner:
            line += "\nРеквизиты ТЧ: " + _collapse([_label(a) for a in inner], 6)
        chunks.append(
            {
                "id": chunk_id(kind_tag, name, "tab", sname),
                "text": line,
                "metadata": {
                    "kind": kind_ru,
                    "kind_tag": kind_tag,
                    "name": name,
                    "level": "tab",
                    "level_ru": "ТЧ",
                    "field": sname,
                    "synonym": section["synonym"],
                    "type_family": "none",
                    "priority": assign_priority(
                        "ТЧ", [], kind_tag, has_context=bool(section["synonym"])
                    ),
                    "source": f"{record['kind']}/{record['name']}.xml",
                },
            }
        )
        for attribute in inner:
            _field_meta(
                f"ТЧ {sname}", attribute["name"], attribute["synonym"],
                attribute["comment"], attribute["types"], code="tab_attr", section=sname,
            )
    for dimension in record["dimensions"]:
        _field_meta(
            "измерение", dimension["name"], dimension["synonym"], dimension["comment"],
            dimension["types"], code="dim",
        )
    for resource in record["resources"]:
        _field_meta(
            "ресурс", resource["name"], resource["synonym"], resource["comment"],
            resource["types"], code="res",
        )
    for form in record["forms"]:
        _field_meta("форма", form["name"], "", "", [form.get("type", "")], code="form")
    for command in record["commands"]:
        _field_meta(
            "команда", command["name"], command["synonym"], command["comment"],
            command["types"], code="cmd",
        )
    for value in record["enum_values"]:
        _field_meta("значение", value, "", "", [], code="enum")
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse 1C XML configuration dump")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="ограничить число объектов (смоук)")
    args = ap.parse_args()
    if not args.root.exists():
        raise SystemExit(f"нет каталога: {args.root}")

    xml_files = sorted(
        path
        for path in args.root.glob("*/*.xml")
        if path.name not in {"Configuration.xml", "ConfigDumpInfo.xml"}
    )
    if args.limit:
        xml_files = xml_files[: args.limit]
    print(f"object xml files: {len(xml_files)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LEXICON.parent.mkdir(parents=True, exist_ok=True)
    kinds: Counter[str] = Counter()
    lexicon: dict[str, dict[str, str]] = {}
    objects_written = 0
    chunks_written = 0
    common_seen = common_indexed = common_skipped = 0
    priority_counter: Counter[str] = Counter()
    th_with_types = th_changed = 0

    with (OUT_DIR / "objects.jsonl").open("w", encoding="utf-8") as obj_fh, (
        OUT_DIR / "chunks.jsonl"
    ).open("w", encoding="utf-8") as chunk_fh:
        for path in xml_files:
            record = parse_object(path)
            if not record:
                continue
            kinds[record["kind"]] += 1
            objects_written += 1
            obj_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            if record["kind"] == "CommonModule":
                common_seen += 1
                if should_index_module(record["comment"], record.get("module_text", "")):
                    common_indexed += 1
                    chunk = build_module_doc_chunk(record)
                    chunk_fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    chunks_written += 1
                    priority_counter[chunk["metadata"]["priority"]] += 1
                else:
                    common_skipped += 1
            else:
                for chunk in build_chunks(record):
                    chunk_fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    chunks_written += 1
                    priority_counter[chunk["metadata"]["priority"]] += 1

            for field in (
                record["attributes"]
                + [a for section in record["tabular_sections"] for a in section.get("attributes", [])]
                + record["dimensions"]
                + record["resources"]
            ):
                if field["types"]:
                    th_with_types += 1
                    if normalize_type_hint(field["types"]) != ", ".join(field["types"][:4]):
                        th_changed += 1

            for field in (
                record["attributes"]
                + [a for section in record["tabular_sections"] for a in section.get("attributes", [])]
                + record["dimensions"]
                + record["resources"]
                + [{"name": form["name"]} for form in record["forms"]]
                + record["commands"]
            ):
                field_name = field["name"]
                if field_name and re.fullmatch(r"[A-Za-zА-Яа-я_][\w]*", field_name):
                    lexicon.setdefault(
                        field_name,
                        {"kind": record["kind_ru"], "object": record["name"]},
                    )
            lexicon.setdefault(
                record["name"], {"kind": record["kind_ru"], "object": record["name"]}
            )

    stats = {
        "objects": objects_written,
        "chunks": chunks_written,
        "by_kind": dict(sorted(kinds.items(), key=lambda item: -item[1])),
        "lexicon_size": len(lexicon),
        "common_modules": {
            "seen": common_seen,
            "indexed": common_indexed,
            "skipped_no_docs": common_skipped,
        },
        "priority": dict(priority_counter),
        "types_hint": {
            "fields_with_types": th_with_types,
            "hints_changed": th_changed,
        },
    }
    (OUT_DIR / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    LEXICON.write_text(json.dumps(lexicon, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("out:", OUT_DIR, "| lexicon:", LEXICON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
