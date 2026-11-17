# 1C MCP RAG Search

[![CI](https://github.com/Smaturus/1c-mcp-rag-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Smaturus/1c-mcp-rag-search/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Smaturus/1c-mcp-rag-search?display_name=tag)](https://github.com/Smaturus/1c-mcp-rag-search/releases/latest) [![Protocol](https://img.shields.io/badge/protocol-MCP%20stdio-purple)](#подключение-к-клиенту)

[![M8ven Score](https://m8ven.ai/badge/mcp/smaturus-1c-mcp-rag-search-1loj34?v=843b594fde481694c14ac1fea53fbe95)](https://m8ven.ai/mcp/smaturus-1c-mcp-rag-search-1loj34?s=readme)

Поисковый слой для выгрузки 1С, доступный LLM-агенту через **MCP**: находит нужную бизнес-логику по BSL-коду и по метаданным конфигурации. Работает локально, без внешних API: данные не покидают машину.

Внутри — гибридный retrieval с двумя независимыми сигналами: семантическим (e5-small + Chroma) и лексическим (собственный BM25), объединёнными через Reciprocal Rank Fusion. Качество измерено на собственном gold-set: `hybrid` — дефолт, потому что на dev-наборе он значимо лучше `vector`, а на независимом hold-out — не хуже. Дополнительно включён source-dedup: не более 2 чанков из одного файла (`MAX_PER_SOURCE=2`, `MCP_1C_MAX_PER_SOURCE=0` отключает).

| Показатель | Значение |
| --- | --- |
| Индекс | **193 299** чанков: 154 560 кода (нарезка по процедурам) + 38 739 метаданных (XML) |
| Лексический индекс | глобальный BM25: 193 299 документов, 237 227 термов, **84 МБ** (`data/bm25_all`, локально) |
| Качество, v2 dev (nDCG@10) | **hybrid 0.442 ± 0.012** против **vector 0.331 ± 0.028**; Δ = −0.112, CI [−0.184; −0.038], p = **0.0037** |
| Качество, v3 hold-out | hybrid 0.217 ± 0.015, vector 0.208 ± 0.020; p = 0.635 — не хуже (исторический расчёт на 71 code-запросе; текущий `--scope code` — 64) |
| Метаданные, 300 кейсов (Hit@3) | **hybrid 98,7 %** · BM25 99,0 % · vector ~85 %; покрытие **25 026 → 38 739** чанков |
| Diversity, v2/v3/v4 (nDCG@10 Δ) | **+0.028 / +0.003 / +0.012**; unique sources **5.86→7.37 / 6.72→7.97 / 5.21→7.47**; latency 48→54 мс (1.115×) |
| Латентность (CPU) | **50–105 мс** `vector`, **100–120 мс** `hybrid`, ~2,4 с `hybrid_rerank`; с dedup — ~50–55 мс (same-process, без MCP round-trip) |
| Инженерные проверки | **308 тестов**, `ruff` — 0, `mypy` — 0 ошибок (37 source-файлов), гейт сложности, CI 3.11/3.12 |


## Задача

Выгрузка 1С — тысячи `.bsl`-модулей и XML-метаданные. Разработчику нужно быстро найти, где реализована конкретная логика, а LLM-агенту — надёжный инструмент поиска вместо `grep`. Проект даёт и то и другое: MCP-сервер со стандартными инструментами и воспроизводимый retrieval-пайплайн с метриками, ADR и публично зафиксированными ограничениями.

## Как это работает

```mermaid
flowchart LR
    Q[query] --> E[e5-small<br/>«query: »]
    E --> C[Chroma cosine<br/>top-N]
    Q --> B[BM25 индекс<br/>193 299 чанков<br/>code_proc + metadata_xml]
    B --> BT[BM25<br/>top-N]
    C --> R{RRF<br/>k=60}
    BT --> R
    C -->|mode=vector| OUT[top-k]
    R -->|mode=hybrid·текущий дефолт| OUT
    R -->|mode=hybrid_rerank| RR[flashrank<br/>ms-marco-MultiBERT-L-12]
    RR --> OUT
```

Cosine по e5-small и глобальный BM25 по 193 299 чанкам двух коллекций (`code_proc` + `metadata_xml`) объединяются по рангам через RRF. Cross-encoder подключается опционально вторым этапом. Устройство — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Быстрый старт

Нужны Python 3.11–3.12, дерево `.bsl` и XML-выгрузка конфигурации, 2+ ГБ на модель и индекс (6–8 ГБ RAM для полной индексации).

```powershell
git clone https://github.com/Smaturus/1c-mcp-rag-search.git
cd 1c-mcp-rag-search
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

$env:MCP_1C_STUDY_ROOT="1C-Corpus\1C_Corpus"          # дерево .bsl и XML выгрузки
# XML-дамп для сборки metadata_xml; по умолчанию не задан
# $env:MCP_1C_METADATA_XML_ROOT="1C-Corpus\1C_Corpus"
$env:MCP_1C_CHROMA_DIR="data\chroma_xml"          # код + метаданные
$env:MCP_1C_BM25_DIR="data\bm25_all"              # глобальный BM25
# опционально: $env:MCP_1C_SKIP_STARTUP_CHECK="1"  # пропустить проверку индекса при старте MCP
# прогрев:      $env:MCP_1C_WARMUP="0"             # отключить фоновый прогрев индекса и модели
#               $env:MCP_1C_WARMUP_DELAY_S="3"     # задержка прогрева после старта (секунды)
# логи (только stderr): $env:MCP_1C_LOG_LEVEL="INFO"   # DEBUG|INFO|WARNING|ERROR
#                       $env:MCP_1C_LOG_JSON="1"      # JSON-строки
#                       $env:MCP_1C_LOG_QUERIES="1"   # opt-in: логировать текст запроса (default 0)
# манифест индекса:     $env:MCP_1C_MANIFEST_PATH="data\manifests\chroma_xml.json"
#   python scripts\build_manifest.py --chroma-dir data\chroma_xml --bm25-dir data\bm25_all --out data\manifests\chroma_xml.json
# локальный eval-suite: python scripts\eval_suite.py --sets v2 --record
#   (gold и data/manifests/ — локально, не в git; не для публичного CI)

python scripts\build_procedure_index.py --no-lock           # code_proc
python scripts\parse_config_xml.py --root $env:MCP_1C_METADATA_XML_ROOT
python scripts\build_metadata_index.py --reset              # metadata_xml
python scripts\build_bm25.py --chroma-dir data\chroma_xml --out data\bm25_all
python scripts\eval_pipeline.py --golden data\eval\gold_set_v2.jsonl --out-dir data\eval\code_proc
```

Первый запуск индексации скачивает `intfloat/multilingual-e5-small`. MCP-сервер стартует с `HF_HUB_OFFLINE=1` (по умолчанию) и берёт модель только из локального кэша, не обращаясь к huggingface.co; `$env:HF_HUB_OFFLINE="0"` разрешает загрузку и для сервера. Корпус по умолчанию — `1C-Corpus\1C_Corpus` в корне репозитория. Legacy-индексатор (символьные окна + текстовый отчёт) остаётся для ablation: `python -m mcp_1c_rag.indexer --reset` и `python scripts\build_bm25.py --chroma-dir data\chroma --out data\bm25`. Смоук — `--files 300 --collection code_proc_smoke --reset`.

## MCP-инструменты

Четыре MCP-инструмента. Основные коллекции — `code_proc` и `metadata_xml`. `code` и `metadata` — legacy: могут быть пустыми и как основные не используются (`code`/`metadata` в `search` ведут в канонические коллекции).

| Tool | Назначение |
| --- | --- |
| `search(query, top_k, mode, collection)` | единый пайплайн: `lexical` / `vector` / `hybrid` (дефолт) / `hybrid_rerank` / `pearson`; `collection`: `code_proc` (`code` — синоним), `metadata_xml` (`metadata` — синоним), `all` (merge через `merge.merged_search`, нормализация `max` — ADR 0011); `top_k` 1–50. `config_xml` в индекс не входит и в поиске не открыт. `focus_kind` / `focus_object` / `focus_field` / `focus_level` / `priority_floor` включают scoped retrieval по метаданным (только `metadata_xml`): L0 точный id → L1 точный косинус внутри объекта → L2 hybrid с фильтром |
| `evaluate_retrieval(query, k, …)` | Hit@k, Recall@k, MRR, nDCG по одному запросу; `collection`: `code_proc` / `metadata_xml` |
| `route_query(query)` | маршрут → `tool=search` + `mode` + `collection`, причина и уверенность |
| `index_stats()` | индекс (каталог, коллекции, размеры, режим) + readiness (`status`), состояние прогрева (`warmup`) и in-memory метрики (`requests_total`, `errors_total`, `latency_ms_*`); текст запросов не отдаёт |

Каждый результат `search` содержит `uri`: `bsl://<путь>` — модуль BSL целиком из `MCP_1C_STUDY_ROOT` (только `.bsl`, путь не выходит за каталог; выбор одной процедуры не поддерживается), `metadata://<вид>/<имя>` — карточка объекта из коллекции XML-метаданных `metadata_xml`. Статические ресурсы `index://stats` и `index://manifest` отдают тот же текст, что `index_stats`, и JSON манифеста; оба не открывают Chroma. Читаются как ресурсы MCP.

Все четыре tools — только чтение: схема аргументов отдаётся с `enum` для `mode`/`collection`, а `ToolAnnotations` помечают их `readOnlyHint=true`, `openWorldHint=false`. Значения вне схемы отклоняются до запуска поиска.

Примеры `search`:

```text
search("ПередЗаписью", mode="lexical", collection="metadata_xml")
search("как настроить обмен", mode="vector", collection="all")
search("НДС с аванса", mode="hybrid", collection="all")
search("ПровестиДокумент", collection="code_proc")
search("Покупатель в заказе", focus_kind="Document", focus_object="Заказ", focus_field="Покупатель")
```

Scoped retrieval (`docs/TZ_METADATA_RAG.md`, §4) отвечает строкой `Скоуп: …` — какой уровень сработал
(`exact_id` / `object_scope` / `object_filtered` / `global`) и какие были заметки (например,
`синоним поля разрешён в каноническое имя`). Синоним поля разрешается по словарю из
`data/metadata_xml/objects.jsonl`; при неоднозначном синониме или отсутствии точного id поиск
переходит на скоуп объекта, а не молча возвращает пусто.

### Legacy Python aliases (not MCP tools)

В модуле `mcp_1c_rag.server` остались обычные Python-функции для совместимости:
`codesearch`, `metadatasearch`, `search_1c_metadata`, `search_knowledge_base`,
`search_hybrid`. Они **не** регистрируются как MCP tools.

Стек: MCP Python SDK 2.x + Chroma + `intfloat/multilingual-e5-small` + собственный BM25 + flashrank (опция).

## Маршрутизация

Правила выбора `mode`/`collection` для `search` — код с тестами ([`router.py`](src/mcp_1c_rag/router.py), [`tests/test_router.py`](tests/test_router.py)), а не текст промпта.

| Признак в запросе | Маршрут |
| --- | --- |
| CamelCase-имена, коды (`НФ-001`), «проводки», «движения», «кто пишет в регистр», «на основании» | `lexical` |
| «как сделать», «почему не работает», «инструкция», «опыт», «лучшие практики» | `vector` |
| требования, ТЗ, регламент, Confluence; смесь точного и смыслового | `hybrid` |
| признаков нет | `hybrid` |


Регрессия — 68/68, но кейсы использовались при настройке. На независимом hold-out v3 роутер даёт 58/100 (43/76 на отвечаемых); основная ошибка — `lexical→hybrid`. Маршрутизация не ухудшает качество, но доказанного прироста нет. Контракт — [ADR 0006](docs/adr/0006-query-routing.md), детали — [docs/EVALUATION.md](docs/EVALUATION.md#маршрутизация).

## Retrieval pipeline

Единая точка входа — `search(query, top_k, mode)` в [`search_modes.py`](src/mcp_1c_rag/search_modes.py).

| Режим | Что делает | Латентность |
| --- | --- | --- |
| `vector` | только cosine (baseline) | ~50–105 мс |
| `pearson` | взвешенный `cos + BM25 + Pearson` (исторический baseline) | ~85–160 мс |
| `hybrid` | cosine + глобальный BM25 через RRF (дефолт) | ~100–120 мс |
| `hybrid_rerank` | RRF + cross-encoder вторым этапом | ~2,4 с |


- **RRF по рангам**: `score(d) = Σ 1/(k_rrf + rank_i(d))`, `k_rrf = 60`.

- **Глобальный BM25** по 193 299 чанкам: собственный инвертированный индекс.

- **Токенизация под 1С**: кириллица, цифры, дефисные коды, CamelCase/snake_case с сохранением исходного токена (ADR 0010).

- **Префиксы e5** (`query: ` / `passage: `) сохраняются.

- **Reranker** переупорядочивает 20 кандидатов RRF, а не заменяет e5.

- Параметры — переменные окружения в [`config.py`](src/mcp_1c_rag/config.py).

```powershell
python -c "from mcp_1c_rag.search_modes import search; print(search('НДС с аванса', top_k=3, mode='hybrid'))"
```

## Chunking по процедурам

`.bsl` режется по границам `Процедура`/`Функция` … `КонецПроцедуры`/`КонецФункции` ([`chunking_procedures.py`](src/mcp_1c_rag/chunking_procedures.py), ADR 0007). Чанк получает префикс `// file: <path> · proc: <name>`; код вне процедур идёт отдельным чанком; длинная процедура делится на части с перекрытием 150 символов. Параметры: `max_chars=1000`, `overlap=150`.

Смоук на 800 файлах: покрытие кода **99,6 %**, чанков сверх 512 токенов **0,3 %**, токены p50/p99/max — 179/472/554. Отчёт — [`data/eval/procedure_chunking_smoke.md`](data/eval/procedure_chunking_smoke.md).

[`chunking_tokens.py`](src/mcp_1c_rag/chunking_tokens.py) и [`chunking_xml_tokens.py`](src/mcp_1c_rag/chunking_xml_tokens.py) — эксперимент: режут по токенам и в обслуживаемый индекс не входят. Отдельный индекс и сравнение качества — только отдельным решением. Коллекцию `config_xml` в текущий индекс не добавлять: это меняет метрики v2/v3.

## Оценка качества

Качество измеряется на двух независимых контурах: **код** (`code_proc`, BSL) и
**метаданные** (`metadata_xml`, карточки объектов конфигурации). Единица релевантности —
файл-источник; повторные чанки схлопываются до расчёта (ADR 0003–0004). v2 — dev-набор,
v3 — независимый hold-out.

### Код (`code_proc`) — ранжирование

**v2, 70 запросов, 4 прогона:**

| Конфигурация | Hit@1 | MRR@10 | nDCG@10 | Recall@10 |
| --- | --- | --- | --- | --- |
| `lexical` | 0.271 | 0.355 | 0.426 | 0.571 |
| `vector` | 0.164 ± 0.018 | 0.266 ± 0.026 | 0.331 ± 0.028 | 0.511 ± 0.044 |
| `pearson` | 0.207 ± 0.038 | 0.313 ± 0.039 | 0.383 ± 0.040 | 0.562 ± 0.053 |
| **`hybrid`** | **0.221 ± 0.008** | **0.368 ± 0.010** | **0.442 ± 0.012** | **0.652 ± 0.024** |

Парный тест (n = 70): Δ nDCG@10 (`vector` − `hybrid`) = **−0.112**, CI [−0.184; −0.038],
p = **0.0037** — на dev `hybrid` значимо лучше `vector`.

**v3 hold-out, 3 прогона:** `hybrid` 0.217 ± 0.015, `vector` 0.208 ± 0.020,
`pearson` 0.229 ± 0.019, `lexical` 0.218; Δ = −0.0097, p = 0.635 — не значимо,
`hybrid` не хуже. (Исторический расчёт на 71 code-запросе; текущий `--scope code` — 64.)

### Метаданные (`metadata_xml`) — покрытие и точность

Для метаданных главный результат — **покрытие**: контент, которого раньше не было в
индексе, а не только перестановка существующих чанков.

| Показатель | До | После |
| --- | --- | --- |
| Чанков в индексе | 25 026 | **38 739** |
| Реквизиты табличных частей | 0 (не извлекались) | **+9 795** |
| Формы | 0 (имена пустые) | **+4 330** |
| Документированные общие модули | 0 | **+142** |

Точность на 300 структурных кейсах (`eval_metadata_xml.py`, top-3):

| Режим | Hit@3 |
| --- | --- |
| **`hybrid` (дефолт)** | **98,7 %** |
| BM25 | 99,0 % |
| `vector` | ~85–86 % |

Векторное качество по типам (до §1 → после):

| Тип | vector Hit@3 до | vector Hit@3 после |
| --- | --- | --- |
| `object` | 45,9 % | ~78 % |
| `register` | 69,0 % | ~85 % |
| `attribute` | 87,2 % | ~90 % |
| `enum` | 100 % | ~80 % (в `hybrid` — 97,5 %) |

> Векторные цифры шумят ±2–5 п.п. из-за HNSW ANN (граф пересобирается в каждом
> процессе); BM25 и `hybrid` детерминированы. Просадка `enum` видна только в чистом
> `vector`, в дефолтном `hybrid` её нет — [docs/TASK_ENUM_VECTOR_RECOVERY.md](docs/TASK_ENUM_VECTOR_RECOVERY.md).

### Scoped retrieval — детерминированный поиск по структуре

Для вопросов «реквизит X в документе Y» вместо глобального ANN работает лестница L0→L3:

| Путь | Результат |
| --- | --- |
| L0 точный id чанка | **30/30**, медиана 4,0 мс |
| L1 точный косинус внутри объекта | 36–82 мс после прогрева |

### Как читать числа

- Код и метаданные **не сравнимы** напрямую: у кода единица — файл (`nDCG@10`), у
  метаданных — чанк объекта (`Hit@3`, структурная истина из выгрузки).
- `± std` — разброс между прогонами, а не доверительный интервал; разница меньше
  разброса и незначимая по парному тесту не считается улучшением.
- Методика, разбивка по типам и воспроизведение — [docs/EVALUATION.md](docs/EVALUATION.md).

Source-dedup (live, 2026-11-06): `max_per_source=2` против `0`, pool=30, same-process.
nDCG@10 Δ **+0.0275 / +0.0030 / +0.0119**; recall@10 Δ **+0.071 / +0.008 / +0.030**;
unique_sources@10 **+1.51 / +1.25 / +2.26**; latency **48.1→53.6 мс** (1.115×). Детали —
локальные заметки `data/local_notes/algo_glm5/final_decision.md` (в git не входят).

## Воспроизводимость

| Параметр | Значение |
| --- | --- |
| Корпус | `code_proc` 154 560 + `metadata_xml` 38 739 в `data/chroma_xml` (локально) |
| Embedding | `intfloat/multilingual-e5-small`, 384 измерения, 512 токенов, префиксы `query:`/`passage:` |
| HNSW | cosine (`store.py`) |
| BM25 | собственный индекс (`bm25.py`), `k1=1.5`, `b=0.75` |
| RRF | `k_rrf = 60` (`MCP_1C_RRF_K`) |
| Дефолтный режим | `hybrid` (`MCP_1C_SEARCH_MODE`) |
| Source diversity | `MAX_PER_SOURCE=2` (`MCP_1C_MAX_PER_SOURCE=0` отключает) |
| Scoped retrieval | порог L1 `MCP_1C_L1_MAX_CHUNKS=500`; словарь синонимов — `data/metadata_xml/objects.jsonl` (`MCP_1C_METADATA_OBJECTS`) |


## Подключение к клиенту

В `mcp.json` (Cursor) или `mcp.servers` (ZCode):

```json
"1c-mcp-rag-search": {
  "command": "D:\\path\\to\\repo\\.venv\\Scripts\\python.exe",
  "args": ["-m", "mcp_1c_rag"]
}
```

После перезапуска клиента появятся **4 tools** (`search`, `evaluate_retrieval`, `route_query`, `index_stats`). Проверка без клиента:

```powershell
python -c "import asyncio; from mcp_1c_rag import server; print(sorted(t.name for t in asyncio.run(server.mcp.list_tools())))"
```

## Разработка и качество

```powershell
pytest -q        # 308 тестов (ML-стек не требуется: импорты ленивые)
ruff check .     # линтер
mypy             # типы (37 source-файлов)
python scripts\check_complexity.py   # гейт сложности (radon)
pytest -q --cov=src/mcp_1c_rag       # покрытие
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)): `ruff` + `mypy` + гейт цикломатической сложности + `pytest` с покрытием на Python 3.11 и 3.12; тяжёлые зависимости импортируются лениво.

| Гейт | Порог | Сейчас |
| --- | --- | --- |
| `ruff` / `mypy` | без замечаний | **0 / 0** |
| Сложность (`radon`) | средняя ≤ 6, блоки > 20 только из baseline, MI ≥ 20 | **4.21 (A)**, 301 блок |
| Baseline сложных функций | не расти, только сокращать | 2 записи: `evaluate_retrieval` (33), `index_metadata` (30) |
| Покрытие | floor 25 %, цель 60 % | **69,5 %** (floor пройден) |
| Unit-тесты | не уменьшать | **308** |


## Структура

```
src/mcp_1c_rag/      37 source-файлов: server, search_modes, scoped, type_hints,
                     bm25, rrf, rerank, router, chunking*, embeddings, store,
                     formatting, metrics, index_guard, dedup
scripts/             сборка индексов, eval, диагностика
tests/               308 тестов
docs/                ARCHITECTURE.md, EVALUATION.md, TZ_METADATA_RAG.md,
                     HISTORY.md, adr/
data/eval/           gold-set и отчёты (индекс — data/eval/README.md)
```

## Ограничения

- HNSW не персистится при `hnsw:sync_threshold=1000000` (защита от chroma#7090): каждый запуск процесса пересобирает индекс из sqlite. Сервер отвечает клиенту за ~2–3 с (проверка при старте считает записи по sqlite, не загружая HNSW), а пересборку HNSW обеих коллекций, загрузку BM25 и e5 делает фоновый прогрев (~35 с после задержки `MCP_1C_WARMUP_DELAY_S`). `search` и `evaluate_retrieval` ждут его окончания: первый поиск сразу после запуска по-прежнему занимает ~35–40 с, после прогрева — ~50–180 мс. Пересборка HNSW держит GIL, поэтому на время прогрева сервер не отвечает и на другие запросы.

- Один писатель; параллельная индексация не поддерживается.

- Инкрементального обновления нет: после изменения выгрузки индекс пересобирается целиком (прерванную сборку можно возобновить).

- Gold-set частично синтетический, e5-small не обучена на BSL: абсолютные метрики скромные, корректно сравнивать конфигурации на одном наборе.

- Выгрузки 1С и векторные индексы в репозиторий не попадают.

- Клетка 2×2 «старая выгрузка × процедурная нарезка» не измерима, остальные сняты до ADR 0010; повторный замер — в roadmap.

## Roadmap

- [ ] Код-ориентированная embedding-модель и новый baseline

- [x] Восстановить vector Hit@3 по перечислениям — `enum_boost` реализован; в дефолтном `hybrid` enum 97,5 % (просадка только в чистом vector) — [docs/TASK_ENUM_VECTOR_RECOVERY.md](docs/TASK_ENUM_VECTOR_RECOVERY.md)

- [x] RRF с весами источников, preprocessing и глубина каналов — проверено, значимого прироста на v2 нет ([docs/HISTORY.md](docs/HISTORY.md))

- [ ] Новый независимый hold-out для маршрутизации (≥ 20 фраз)

- [ ] Повторный замер 2×2 исправленным токенизатором BM25

- [ ] English README (`README.en.md`)

- [ ] Ресурс `bsl://` с выбором процедуры (`?proc`) и поле `proc` в выдаче `search`

Завершённые этапы и отклонённые гипотезы — [docs/HISTORY.md](docs/HISTORY.md).

## Документация

| Документ | Содержание |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | компоненты, потоки данных, хранение, риски |
| [docs/EVALUATION.md](docs/EVALUATION.md) | методика, наборы, метрики, воспроизведение, scoped retrieval |
| [docs/TZ_METADATA_RAG.md](docs/TZ_METADATA_RAG.md) | ТЗ на доработку: чанки (§1), типы (§2), CommonModules (§3), scoped retrieval (§4) со статусами |
| [docs/HISTORY.md](docs/HISTORY.md) | таймлайн и отклонённые гипотезы |
| [docs/adr/](docs/adr/) | архитектурные решения со статусами |
| [data/eval/README.md](data/eval/README.md) | индекс отчётов: актуально / историческое / superseded |
| [CHANGELOG.md](CHANGELOG.md) | история релизов |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) | как внести изменение и сообщить об уязвимости |


## Данные и безопасность

В репозитории нет выгрузок 1С, готовых индексов и персональных данных. Примеры и скриншоты используют стандартные имена объектов конфигурации; абсолютные пути в отчётах заменены на относительные. О проблеме — [SECURITY.md](SECURITY.md).

## Лицензия

MIT — см. [LICENSE](LICENSE).

## Контакты

Автор — **Sergey Matyukhin**.

- GitHub: [@Smaturus](https://github.com/Smaturus)

- Email: [smaturus@gmail.com](mailto:smaturus@gmail.com)


