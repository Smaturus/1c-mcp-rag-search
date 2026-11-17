# Changelog

Все заметные изменения проекта. Формат — [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/),
версии — [SemVer](https://semver.org/lang/ru/).

## [Unreleased]

### Added

- Scoped retrieval по метаданным (`docs/TZ_METADATA_RAG.md`, §4): `mcp_1c_rag/scoped.py`
  и аргументы `search` — `focus_kind`, `focus_object`, `focus_field`, `focus_level`,
  `priority_floor`. Лестница L0 (точный id чанка) → L1 (точный косинус по чанкам объекта
  через `get(where=...)`) → L2 (hybrid с `where` и BM25-маской по префиксу id) → L3
  (глобальный поиск). Ответ начинается строкой `Скоуп: …` с уровнем и заметками.
- Словарь синонимов полей (`scoped.FocusIndex`) из `data/metadata_xml/objects.jsonl`:
  `Покупатель → Контрагент` разрешается до построения id; неоднозначный синоним
  отправляет запрос в L1, а не в пустой результат.
- `store.get_records(ids=… | where=…, include_embeddings=…)` — выборка без ANN;
  `store.query_collection(..., where=…)`; `search_modes.search(..., where=…, id_prefix=…)`
  с фильтрацией обеих ветвей RRF до фузии. Режим `pearson` с `where` отклоняется.
- `mcp_1c_rag/type_hints.py` — `normalize_type_hint()` и `type_family()`: нормализация
  префиксов `cfg:/xs:/v8:`, сворачивание `*Object.*` в `*Ref`, приоритет конкретных ссылок
  над `AnyRef`/`DefinedType`, обрезка с маркером `(+N)`. 17 тестов.
- Конфиг: `MCP_1C_L1_MAX_CHUNKS` (500 по умолчанию, guardrail для L1),
  `MCP_1C_METADATA_OBJECTS` (путь к `objects.jsonl`).
- §1 ТЗ: `parse_config_xml` — `assign_priority` (high/medium/low), `chunk_id` с
  ASCII-кодами уровней (`attr`/`tab`/`tab_attr`/`dim`/`res`/`form`/`cmd`/`enum`),
  `build_chunks` v2 (типы реквизитов в summary через `normalize_type_hint`, `Родитель:`
  в field-чанках, реквизиты ТЧ внутри чанка секции), поле `priority`/`type_family` в
  metadata. `scoped.resolve_metadata_id` — id-агностичный резолв legacy-/ascii-id.
  Дополнительно: реквизиты ТЧ извлекаются из `TabularSection/ChildObjects`, имя формы —
  из текста `<Form>`, значения перечислений остаются в summary (счётчиками — только
  формы/команды), жёсткий кап summary 1 400 символов. Переиндексировано: 40 575 чанков
  → 39 151 в индексе (выполнено 2026-11-16).
- Регресс метаданных после §1 (`eval_metadata_xml.py`, 300 кейсов, top-3): vector
  **85,0 %** (было ~75 %), BM25 **99,0 %** (было 99,7 %); `object` +32,9 п.п.,
  `register` +19,1 п.п., `attribute` +3,0 п.п.; `enum` vector −22,5 п.п. (BM25 100 %).
- §3 ТЗ: `parse_config_xml` — `module_doc()`/`should_index_module()` (порог 200 симв.),
  `build_module_doc_chunk()` (level `module_doc`, priority high); общие модули
  индексируются по документации `<Comment>` + `# doc:` + шапки. Итог: 554 модуля,
  142 индексировано, 412 пропущено; 40 163 чанков → 38 739 в индексе (2026-11-17).
  `stats.json` дополнен `common_modules`, `priority`, `types_hint` (AC1.3/AC2.4/AC3.1).
  После §3 метрики без сдвига: vector 84,3 % (−0,7 п.п. шума), BM25 99,0 %.

### Changed

- `search` принимает `focus_*` только для `metadata_xml`/`metadata` (при заданном focus
  коллекция по умолчанию — `metadata_xml`); для BSL-коллекций возвращается ошибка.

_§1 реализован и переиндексирован; пересчёт метрик v2/v3 по коду (`code_proc`) остаётся
впереди (§1 код не трогал)._

## [0.6.0] — 2026-11-09

### Added

- Отрицательный результат RRF-тюнинга (`data/eval/rrf_experiments_2026-10-23.md`):
  веса 1.5/2/3, query preprocessing, глубины 20–50 не дают значимого прироста
  на v2; изменения в прод не внедрялись.

### Removed

- **Breaking (MCP surface):** tools `codesearch`, `metadatasearch`,
  `search_1c_metadata`, `search_knowledge_base`, `search_hybrid` больше не
  регистрируются в MCP. Остаются 4: `search`, `evaluate_retrieval`,
  `route_query`, `index_stats`. Эквиваленты через `search`:
  `collection="metadata_xml"` + `mode="lexical"`;
  `collection="all"` + `mode="vector"|"hybrid"`.
  Python-алиасы прежних имён сохранены в `server.py` (не MCP tools).
  `route_query` возвращает `tool=search` + `mode` + `collection`.

### Changed

- В README зафиксировано: нарезка по токенам (`chunking_tokens.py`,
  `chunking_xml_tokens.py`) экспериментальная и в обслуживаемый индекс не входит.
  `config_xml` в текущий индекс не добавляется.
- Манифест индекса, схема 2: `hnsw` читается из `collection_metadata` sqlite
  по коллекциям из того же списка имён, что и карта `collections`
  (`space`, `sync_threshold`), а не из переменной окружения.
  Загрузчик принимает схему 1 и пишет предупреждение «манифест устарел,
  пересоберите». Расхождение HNSW на старте — предупреждение
  `manifest_hnsw_mismatch`, старт не блокируется.
- **MCP surface:** схемы аргументов всех 4 tools типизированы (`Literal` +
  `Field`): `mode` и `collection` отдаются как `enum`, `top_k`/`k` — в
  диапазоне 1–50; значения вне схемы отклоняются SDK до запуска поиска
  (регистр больше не нормализуется: `"HYBRID"` — ошибка). Все tools помечены
  `ToolAnnotations` (`readOnlyHint=true`, `destructiveHint=false`,
  `idempotentHint=true`, `openWorldHint=false`).
- `search(collection="code"|"metadata")` теперь ищет в `code_proc` /
  `metadata_xml` (раньше — в пустой legacy-коллекции `code` и в `metadata`).
  `config_xml` в `search` не открыт, пока коллекции нет в обслуживаемом
  Chroma-каталоге и глобальном BM25.
- `evaluate_retrieval` принимает `collection="code_proc"|"metadata_xml"`
  (раньше — только `code`/`metadata`, хотя описание tool предлагало канонические имена).
- MCP-сервер по умолчанию стартует с `HF_HUB_OFFLINE=1`: модель берётся только
  из локального кэша, обращений к huggingface.co при старте больше нет.
  Скрипты индексации флаг не выставляют (первая загрузка модели — там);
  `HF_HUB_OFFLINE=0` разрешает загрузку и для сервера. Если модели нет в кэше,
  сервер падает при первом поиске, а не скачивает её.
- `scripts/diag/mcp_stdio_smoke.py` переписан на 4 текущих tools (раньше вызывал
  `codesearch`/`metadatasearch`): запросы к коду и XML-метаданным, синонимы
  `code`/`metadata`, отказ для `config_xml`, проверка отсутствия обращений к
  huggingface.co; код выхода 1 при провалах.
- README: актуализированы счётчики — **258 тестов / 35 source-файлов mypy**.
- Скрипты пилота токенизации и XML-индекса и тесты парных прогонов
  (`test_eval_model_pair`, `test_eval_report_pair`). Локальные индексы и
  прогоны в `data/` не коммитятся. Счётчики README: **258 тестов / 35 source-файлов mypy**.
- Нарезка по токенам для BSL и XML (`chunking_tokens.py`,
  `chunking_xml_tokens.py`) с тестами. Скрипты и отчёты эксперимента в коммит
  не входят.
- `bsl://` принимает модуль до 5 МиБ (`MCP_1C_BSL_MAX_BYTES`, раньше 256 КБ).
  Крупнейший модуль корпуса — 3,9 МБ; при старом лимите Cursor показывал отказ
  как «resource not found».
- Ресурсы MCP: `bsl://{+path}` отдаёт модуль целиком (выбор процедуры `?proc` —
  roadmap), `metadata://{kind}/{name}` — карточка объекта XML-метаданных из
  Chroma. `index://stats` — тот же текст, что `index_stats` (counts из sqlite),
  `index://manifest` — JSON манифеста. `search` печатает `uri=`. Построение URI
  в `uris.py` (только stdlib). `IndexBusy` и `FileNotFoundError` при чтении
  карточки становятся `ResourceError`. Обход `bsl://..` SDK отвечает
  `ResourceNotFoundError`, файл вне корня не читается.
- Холодный старт MCP: ответ на `initialize` за ~2,4 с вместо ~25–27 с.
  Проверка при старте (`startup.py`) берёт число записей коллекций из
  `chroma.sqlite3` (`manifest.list_collection_counts`), а не первым `count()`
  через API, который загружал сегменты и пересобирал HNSW (~21 с для
  `code_proc`); если sqlite не дал положительного числа — прежний `count()`.
- Фоновый прогрев (`warmup.py`): после задержки `MCP_1C_WARMUP_DELAY_S`
  (по умолчанию 3 с — пересборка HNSW держит GIL, клиент должен успеть пройти
  initialize и получить списки) загружаются HNSW `code_proc` и `metadata_xml`,
  BM25 и e5 (~33 с). `search`/`evaluate_retrieval` ждут его окончания (до 300 с),
  `index_stats` показывает `warmup=…`; размеры коллекций читаются из sqlite,
  без `count()` через API Chroma.
  Поиск после прогрева — ~50–180 мс; первый поиск сразу после старта — как
  раньше (~36–39 с). `MCP_1C_WARMUP=0` отключает прогрев.
- Документация разделена на входную и историческую: README описывает текущее
  состояние; методика — `docs/EVALUATION.md`, хронология и отклонённые
  гипотезы — `docs/HISTORY.md`, индексы — `docs/adr/README.md` и
  `data/eval/README.md`.
- Устранены расхождения в числах (74 теста, 81 МБ BM25, ADR 0001–0010),
  исправлены относительные ссылки в `docs/ARCHITECTURE.md`, отчёт
  `data/eval/v3_router.md` перекодирован в UTF-8.
- Из публичных JSON-отчётов удалены абсолютные локальные пути: provenance
  переведён в относительные пути.
- Презентации (RU/EN и one-pager) пересобраны: актуализированы термы и размер
  BM25, убраны устаревшие замеры reranker и латентности.
- Диагностические скрипты и `index_tick_ctl.py` больше не содержат абсолютных
  локальных путей. Каталог корпуса по умолчанию —
  `PROJECT_ROOT/1C-Corpus/1C_Corpus`, отчёт —
  `PROJECT_ROOT/1C-Corpus/1C_Corpus_Report` (не `~/Study` и не
  `~/Study_Report`). Удалена пустая заглушка `docs/INDEXING_TICKS.md`.
- Legacy-коллекции `code` и `metadata` могут быть пустыми и не используются
  как основные. Основные — `code_proc` и `metadata_xml`.
- `bsl://` отдаёт модуль целиком; выбор процедуры `?proc` остаётся в roadmap.
- Прогрев может держать GIL при загрузке модели и пересборке HNSW (десятки
  секунд). Для stdio это известное ограничение; HTTP в этой версии нет.
- Нарезка по токенам (`chunking_tokens.py`, `chunking_xml_tokens.py`) —
  эксперимент и в обслуживаемый индекс не входит. `config_xml` в текущий
  индекс не добавлен.
- Удалены заметки спикера `docs/presentation/en/NOTES_RU.md` и текст выступления
  `docs/presentation/en/SPEECH_EN.md`. В репозитории остаются слайды (PPTX/PDF)
  и `ONE_PAGER_EN.pdf`.
- Из репозитория убраны генераторы колод и исходник one-pager:
  `docs/presentation/build_deck.py`, `docs/presentation/en/build_deck_en.py`,
  `docs/presentation/en/build_one_pager_en.py`,
  `docs/presentation/en/generate_screenshots.py`,
  `docs/presentation/en/one-pager-en.pptx`.
- Каталог `docs/presentation/en/screenshots/` убран из репозитория.

## [0.5.0] — 2026-10-23

### Added

- **Независимый hold-out v3** (`data/eval/gold_set_v3_holdout.jsonl`): 100 запросов
  из 23 доменов, file-level разметка с полями `scope` / `answerable` / `confidence`;
  71 code + 5 metadata + 24 out-of-scope (платформенные механизмы, регламентированная
  отчётность, РИБ, давальческое сырьё). Набор **не использовался для настройки**.
- 10 лексических якорей (`data/eval/anchors_v3.jsonl`) — короткие точные фразы,
  которые обязаны находить конкретный файл в top-3; сейчас 10/10.
- `scripts/validate_goldset_v3.py`, `scripts/eval_anchors.py`,
  `scripts/eval_router_v3.py`; в `eval_pipeline.py` — фильтры `--scope` и
  `--answerable-only`; отчёты `data/eval/gold_set_v3_report.md`,
  `data/eval/v3_report.md`, `data/eval/v3_router.md`, `data/eval/v3_anchors.md`.
- **ADR 0010: CamelCase-aware токенизация BM25.** Токенизатор разбивает
  CamelCase/snake_case, сохраняя исходный токен; глобальный BM25 пересобран
  (179 586 документов, 236 320 термов, 81 МБ).

### Changed

- **Исправлен дефект BM25-токенизатора** (ADR 0010): запрос «заказ покупателя»
  теперь совпадает с `ЗаказПокупателя`. Лексика на v2 выросла с 0.116 до 0.426
  nDCG@10, hybrid — с 0.301 до **0.442 ± 0.012**; vector 0.331 ± 0.028.
  Paired vector−hybrid: Δ = −0.112, CI [−0.184; −0.038], p = **0.0037**.
- v3 hold-out, 3 прогона: lexical 0.218, vector 0.208 ± 0.020, pearson
  0.229 ± 0.019, hybrid 0.217 ± 0.015; Δ(vector−hybrid) = −0.0097,
  CI [−0.049; +0.030], p = 0.635 — не значимо, hybrid не хуже vector.
- **ADR 0009 отклонён**: «сдвиг лидера hybrid→vector» был артефактом дефектного
  токенизатора, а не свойством процедурной нарезки. Дефолт `hybrid` подтверждён
  и не меняется.
- Роутер на v3: **58/100 (58 %)**, основная ошибка `lexical→hybrid` (21 случай);
  правила не распознают естественные имена в кавычках. На hold-out не тюнинговали.
- Metadata-scope v3 (5 запросов, 3 прогона): `hybrid` 0.767 ± 0.058,
  `lexical` 0.677, `vector` 0.533 ± 0.115 (индикативно, n=5).

## [0.4.0] — 2026-10-23

### Added

- **`scripts/eval_paired.py`** — парное сравнение режимов по per-query значениям:
  bootstrap 95 % CI, paired t-test, Wilcoxon только справочно (33/70 ничьих,
  отбрасывание ничьих занижает p). `--runs-glob` усредняет несколько прогонов,
  `--report` оставляет одиночный прогон. Отчёт — `data/eval/code_proc/report_paired.md`.
- **Ablation 2×2 «выгрузка × нарезка»** (`data/eval/ablation_2x2.md`): клетка
  «текущий экспорт × символьная нарезка» измерена заново (4 прогона:
  vector 0.165 ± 0.013, hybrid 0.205 ± 0.007); старая клетка — исторические
  агрегаты (0.176 / 0.209); клетка «старый экспорт × процедурная» **не измерима**
  (дамп утрачен). Вывод: сдвиг лидера объясняется **нарезкой** (эффект +0.174 / +0.096),
  эффект экспорта — в пределах шума; interaction не оценён.
- **English presentation kit** (`docs/presentation/en/`): 12-слайдовый deck (PPTX/PDF)
  и one-pager (`ONE_PAGER_EN.pdf`).

### Changed

- **Корпус пересобран:** 179 586 чанков (154 560 процедурных BSL + 25 026 XML-метаданных);
  MCP переключён на `data/chroma_xml` + `data/bm25_all`, коллекции `code_proc` / `metadata_xml`.
  Метрики gold-set v2 (4 прогона): `vector` **0.339 ± 0.023**, `hybrid` 0.301 ± 0.017,
  `pearson` 0.337 ± 0.030; лидер сменился с hybrid на vector.
- **ADR 0009 — proposed:** дефолт `MCP_1C_SEARCH_MODE=hybrid` не меняется.
  Парный тест: Δ(vector−hybrid) = +0.037, 95 % CI [−0.015; +0.086], p = 0.158 —
  не значимо. Отчёт — `data/eval/code_proc/report_paired.md`.
- README, ARCHITECTURE и ADR 0009 обновлены под новый корпус и ablation.
  English README — отдельным шагом.
- Инженерные метрики: **72** unit-теста, mypy **22** модуля, complexity
  **143 блока / средняя 4.37 (A) / MI 23.0**; CI зелёный.

### Fixed

- Из git убраны локальные артефакты `data/bm25_all` (60 МБ), `data/pytest_tmp`
  и `.coverage`; шаблоны добавлены в `.gitignore`.
- README больше не описывает старый корпус (124 253 чанка, hybrid 0.209) как текущий.

## [0.3.0] — 2026-10-22

- **Метаданные из XML-выгрузки** (`parse_config_xml.py`, `build_metadata_index.py`, ADR 0008): 5 911 объектов, 25 026 чанков (объект/реквизит/ТЧ/измерение/форма/команда/значение), словарь 11 850 имён. A/B на 300 кейсах: BM25 Hit@3 93,0 % → **99,7 %**. HNSW sync threshold (`MCP_1C_HNSW_SYNC_THRESHOLD`) обходит chroma#7090.

### Added

- **Контракт маршрутизации** (`router.py`, ADR 0006): `route_query` и три
  MCP-инструмента `search_1c_metadata` (BM25 lexical), `search_knowledge_base`
  (vector), `search_hybrid`. Режим `search(mode="lexical")`. 24 размеченных
  routing-кейса — 100 %; end-to-end nDCG@10 не хуже фиксированного hybrid.
- **Chunking BSL по процедурам** (`chunking_procedures.py`, ADR 0007):
  путь и имя процедуры в тексте чанка, части для длинных процедур, модули без
  процедур — fallback. Смоук: покрытие кода 99,6 %, сверх лимита 512 токенов 0,3 %.
- `scripts/build_procedure_index.py` — сборка отдельной коллекции `code_proc`
  (отдельная база, чекпоинт, возобновление); `scripts/eval_chunking.py`,
  `scripts/smoke_procedure_chunking.py`.
- `scripts/check_embedding_tokens.py` — измерение лимита e5 на полном индексе:
  32,1 % чанков длиннее 512 токенов (метаданные — 78 %).
- `scripts/check_complexity.py` + CI-гейт сложности (radon) и покрытие с floor 25 %.
- `scripts/eval_router.py`, `data/eval/routing_cases.jsonl`.
- **Роутер, ревизия 2:** feature-based признаки (точное имя, реквизит, лексика,
  сильная семантика, диагностика, отрицание, маркеры требований), правила
  «точное имя + смысл/диагностика → hybrid», «отрицание отсутствия → hybrid»,
  «одиночное имя после реквизит/опция/поле → hybrid». Регрессионный набор
  68 кейсов — 100 %; blind Part-3 (20 кейсов, SHA-256 зафиксирован) до правок —
  75 %, после — 20/20 (переведён в dev). Закрыты провалы «вылетает ошибка»,
  «документ без движений», «не трогай X, объясни…». ADR 0006 обновлён.

### Changed

- README: разделы «Маршрутизация запросов», «Chunking по процедурам»,
  «Embedding model», «Quality gates»; позиционирование контактов —
  Technology Executive | Enterprise AI & RAG Architecture.
- `build_bm25.py`: параметр `--id-prefix` для отдельной коллекции.

## [0.2.2] — 2026-10-21

### Added

- **Gold-set v2** (`scripts/make_goldset_v2.py`): 70 запросов в естественных
  формулировках (30 курируемых доменных + 40 по реальным объектам конфигурации).
  Отчёты: `data/eval/v2/`.
- ADR 0005: natural-набор, сравнение с v1 и ограничения авточасти.

### Changed

- Абсолютные метрики выросли (vector nDCG@10 0.143 → 0.176), а разрыв hybrid над
  vector честно сократился: +39 % → **+19 %** (0.209 против 0.176). Выводы о
  выборе hybrid и о проигрыше reranker не изменились.
- README, презентация и PDF обновлены под gold-set v2.

## [0.2.1] — 2026-10-21

### Fixed

- **Методика eval:** nDCG@10 больше не учитывает повторные чанки одного файла
  как отдельные попадания. Добавлен `unique_sources`, регрессионные тесты;
  метрики пересчитаны (hybrid nDCG@10 0.378 → 0.199). См. ADR 0004.
- Обновлены все опубликованные цифры в README, ADR, презентации и тексте
  выступления — после внешнего ревью.

### Added

- ADR 0004 (схлопывание дубликатов в метриках), 6 регрессионных тестов (39 всего).
- `scripts/diag/README.md`: диагностические скрипты явно помечены как
  исследовательские артефакты, не входящие в пайплайн.

### Changed

- Проект переименован: `mcp-1c-homework` → **`1c-mcp-rag-search`**. Изменены
  репозиторий, distribution и import-пакет (`mcp_1c_homework` → **`mcp_1c_rag`**),
  console-скрипты (`1c-rag-search`, `1c-rag-build-index`), имя MCP-сервера,
  все импорты, документация и ссылки.
- README переписан в продуктовом тоне: результаты, архитектура, решения,
  ограничения и roadmap вместо «учебных» формулировок.

## [0.2.0] — 2026-10-21

### Added

- Глобальный BM25-индекс (`bm25.py`: `Bm25Index`) по всем чанкам коллекции:
  инвертированный индекс, компактное хранение (npz + json), сборка `scripts/build_bm25.py`.
- Reciprocal Rank Fusion (`rrf.py`) и гибридный поиск `hybrid_search`.
- Cross-encoder reranker (`rerank.py`, flashrank + `ms-marco-MultiBERT-L-12`),
  режим `hybrid_rerank`.
- Единый MCP-tool `search(query, top_k, mode, collection)` с режимами
  `vector` / `hybrid` / `hybrid_rerank` / `pearson`.
- Eval-контур: `eval_metrics.py` (file-level метрики), `scripts/make_goldset.py`,
  `scripts/eval_pipeline.py`, отчёты `data/eval/report_pipeline.{md,json}`.
- Бенчмарк латентности `scripts/bench.py` → `data/eval/bench.md`.
- Оценка воспроизводимости: `scripts/eval_stability.py` (mean ± std по
  нескольким независимым прогонам eval).
- Документация: `docs/ARCHITECTURE.md`, ADR 0001–0003, обновлённый README
  (пайплайн, evaluation, Decision Log).
- Инженерная обвязка: `ruff`, `mypy`, `pytest` (33 теста), GitHub Actions CI,
  `LICENSE`, метаданные пакета.

### Changed

- Токенизация BM25: сохраняются аббревиатуры и дефисные коды 1С (`НФ-001`).
- `Candidate` вынесен в лёгкий `models.py`; тяжёлые импорты (Chroma,
  sentence-transformers, flashrank) стали ленивыми — unit-тесты и CI не требуют ML-стека.
- Дефолтный режим поиска — `hybrid` (по результатам замеров).

### Fixed

- Восстановлен индекс после повреждения HNSW (chroma#7090): пересборка из sqlite,
  защита `hnsw:sync_threshold`, бэкапы.
- Метрики eval переведены с чанков на файлы (см. ADR 0003).

## [0.1.0] — 2026-10-18

### Added

- Первый MCP-сервер: `codesearch`, `metadatasearch`, `evaluate_retrieval`.
- Индексация `.bsl` и отчёта конфигурации, Chroma + e5-small.
- Интерактивный `evaluate_retrieval` (Hit@k / Recall@k / MRR / null-tail).
- Взвешенный гибрид cosine + BM25 + Pearson (режим `pearson`).
