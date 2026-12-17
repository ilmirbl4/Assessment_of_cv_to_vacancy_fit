# Эксплуатация GLiNER N13

## Упаковка и проверка

Запускайте команды из корня проекта. `NER_RESEARCH_DIR` указывает на каталог исследования
с `ner_runs`, `ner_onnx_exports` и `ner_validation.jsonl`. Для упаковки достаточно CPU.
В рабочем образе отдельное окружение `/opt/ner` содержит GLiNER, Transformers 4.51.3
и CPU PyTorch 2.8.0 для collator. Бэкенд продолжает использовать прежнее окружение моделей.

```bash
NER_RESEARCH_DIR="$(realpath ../NER)"
N13_RUN="$NER_RESEARCH_DIR/ner_runs/gliner_ft_w32_seed3407_auto_v1_top12_noemb"
N13_EXPORT="$NER_RESEARCH_DIR/ner_onnx_exports/gliner_ft_w32_seed3407_auto_v1_top12_noemb_05b5a54db56fb794"

python3.12 -m venv backend/.venv-ner
backend/.venv-ner/bin/python -m pip install -r backend/requirements-ner-tools.txt
backend/.venv-ner/bin/python backend/scripts/package_n13.py \
  --run "$N13_RUN" --export "$N13_EXPORT" --output models/gliner-n13
mkdir -p data/artifacts
backend/.venv-ner/bin/python backend/scripts/verify_ner.py \
  --model models/gliner-n13 \
  --validation "$NER_RESEARCH_DIR/ner_validation.jsonl" \
  --reference "$NER_RESEARCH_DIR/ner_throughput_lowram_results/configs/N13_onnx_fp32_t4_b1/predictions.jsonl" \
  --benchmark --report data/artifacts/n13-parity.json
```

При повторной упаковке укажите новый каталог назначения, проверьте его и переключите `ML_NER_PATH`. Проверка сравнивает
все 158 вакансий и завершается с кодом 1 при изменении спанов, превышении допуска
по score или отклонении F1. `--from-checkpoint` вместо `--export` экспортирует
сохранённый `best` при отсутствии готового FP32-каталога. Новый граф также
должен пройти `verify_ner` перед развёртыванием.

Для переноса на сервер запустите `sh deploy/package-artifacts.sh` и перенесите
архив с отчётом проверки. Сохраните прежний образ, Frida и `models/manifest.json`
для отката. На сервере выставьте права чтения артефактов для UID 10001 и
проверьте `python3 backend/scripts/download_models.py --verify`.

В существующем `ml/.env` замените настройки NER по шаблону `ml/.env.example`.
Путь в контейнере `/models/gliner-n13`, Python `/opt/ner/bin/python`,
`ML_NER_THREADS=4`, `ML_NER_BATCH_SIZE=1`. Удалите строки
`ML_NER_MAX_TOKENS` и `ML_NER_OVERLAP`. Остальные ML-параметры берутся из
своих настроек. Установите `COLLECTOR_INCREMENTAL_INTERVAL_MIN=2880` в
`collector/.env`. На сервере измерьте память общего backend и задержку подбора
при активном сборе перед выбором ограничений контейнера.

## Действующая PostgreSQL

1. Сохраните резервную копию БД. Проведите миграцию и пилот на отдельной копии.
   Сверьте `missing_raw`: для старых строк без исходной записи повторно
   загрузите её из источника. При повреждении поля ошибка пересчёта содержит
   идентификатор вакансии. Исправляйте данные источника или повторяйте загрузку.
2. Соберите новый образ. Примените миграцию на целевой БД после проверки копии.
   В фазе подготовки старое приложение может обслуживать запросы с
   `DB_AUTO_MIGRATE=false`, используя свой образ и модель. Новый backend
   на заполненной БД потребует явной активации.

```bash
docker compose build backend
docker compose run --rm --no-deps backend python -m app.db.migrate
docker compose run --rm --no-deps backend python -m app.bootstrap.pipeline_n13 plan
docker compose run --rm --no-deps backend python -m app.bootstrap.pipeline_n13 backfill --limit 100
```

`plan` читает состояние и счётчики. `plan --list-invalid-raw` выводит ID строк,
которым нужна повторная загрузка. Подготовка регистрирует N13 в реестре, пишет
результаты в staging и общий кеш. Для повторной проверки staging передайте
`plan --pipeline-id <target>`, где значение `target` напечатала команда
`backfill`. Повторный запуск с лимитом продолжает с первых ещё отсутствующих
или устаревших анализов. Старый активный pipeline сохраняет доступ к прежним
требованиям. В `backfill` без лимита переходите после приёмки пилота.

```bash
docker compose run --rm --no-deps backend python -m app.bootstrap.pipeline_n13 backfill --reference
```

Опция `--reference` заранее готовит признаки 20 000 эталонных вакансий.
Команда переиспользует готовые векторы и прогнозы. При необходимости остановите
процесс и повторите ту же команду. Файл вакансий для эталона доставляется
вместе с моделями. Новая версия вычисляет признаки по новому NER.

## Окно переключения

Остановите старый backend и дождитесь завершения активного сбора. Снова
выполните `backfill` для поправок, полученных после подготовки. При активации
БД повторно проверит полноту, хеши и ревизии исходных данных. Команда
заблокирует переключение при устаревших анализах.

```bash
docker compose stop backend
docker compose run --rm --no-deps backend python -m app.bootstrap.pipeline_n13 backfill
docker compose run --rm --no-deps \
  -v "$PWD/data/artifacts/n13-parity.json:/tmp/n13-parity.json:ro" \
  backend python -m app.bootstrap.pipeline_n13 activate --parity-report /tmp/n13-parity.json
docker compose up -d backend
docker compose logs --tail=100 backend
```

Проверьте `GET /api/v1/status`, подбор по существующему резюме, карточку
с повторяющимся навыком и последующий сбор. Поле `ner_sources` возвращает
исходные строки, а `occurrences` содержит позиции и оценки модели. Координаты
`raw-codepoints-v1` индексируют кодовые точки Python. При отображении React
использует `Array.from(raw).slice(start, end)` и экранирует текст. Для старых
координат действует `normalized-codepoints-v1`.

## Откат

Сохраните прежний образ и его настройки до начала работ. Для возвращения
предыдущего активного pipeline при прежнем снимке данных остановите backend,
уточните прежний ID по плану и выполните команду новым образом.

```bash
docker compose run --rm --no-deps backend python -m app.bootstrap.pipeline_n13 rollback --pipeline-id "$PREVIOUS_PIPELINE_ID"
```

Затем запустите предыдущий образ с его `ml/.env`, Frida и
`DB_AUTO_MIGRATE=false`. Миграция 0004 остаётся применённой. При появлении
новых вакансий, закрытий или изменении источника быстрый откат остановится.
В этом случае используйте сохранённый предыдущий образ в окне обслуживания
для его штатного пересчёта текущей БД. Проверьте этот сценарий на копии перед
операцией, включая доступность старого эталона и артефактов.

## Наблюдение

Журнал `Vacancy NER` выводит исходные записи, пустые входы, дубли пакета,
попадания и промахи PostgreSQL, успешные и ошибочные инференсы, число ONNX-окон,
время операций кеша и внутривакансионные повторы. `Vacancy ingest` содержит
время хранения и подготовки векторов. Текущие REST-эндпоинты мониторинга
используют свои стандартные источники данных. Сопоставьте логи, RSS, CPU и
P50/P95 подбора с режимом без сбора перед оценкой ёмкости.

Модальность вычисляется по локальному пункту. Явное отрицание требования
и неоднозначная альтернатива отображаются без оценки покрытия. Контекстный
guard сохраняет различия в квалификаторах вне спана. Для составных требований
к образованию доступна исходная формулировка. Разбор условий AND/OR остаётся
за рамками этого релиза.

## Локальная приёмка и фиксируемая версия

Профили NER задаёт отдельная переменная `ML_NER_THREADS`. Для сервера с четырьмя
ядрами используйте профиль `2`, для стенда с большим запасом CPU — `4`.
В обоих случаях работают FP32, batch 1, один inter-op поток и последовательный
планировщик ORT. Число intra-op потоков не закрепляет ядра за дочерним процессом.
В лимитах CPU/RAM учитывайте backend, worker, обе модели сопоставления и PostgreSQL.
Запуск NER-worker имеет таймаут 300 секунд, обмен на одну вакансию — 120 секунд.
После таймаута обмена backend завершает worker и запускает новый при повторе.
Неуспешный инференс не появляется в постоянном кеше.

Новый downstream pipeline регистрирует свою версию модальности, дедупликации,
проверяемости и формулы представления отсутствующего процента. Условие со
статусом ручной проверки содержит причину и исходный фрагмент с полуоткрытыми
координатами в записи `occurrences[].review`. `coverage_partial` в карточке
и выдаче обозначает неполноту проверки. При наличии проверяемых условий
процент относится к ним. При отсутствии таких условий API возвращает
`match_percent: null`, а интерфейс показывает, что значение отсутствует.
Желательные условия сохраняют прежний вклад в числитель и правило знаменателя.
Необязательные и требующие уточнения условия исключаются из расчёта.
Образовательный guard ловит явные альтернативы и условные формулировки в пределах
распознанного пункта. Возможны пропуски при неявной связи частей или пропуске
моделью самих образовательных спанов, а при слитном пункте возможен захват
соседнего условия. Исходные NER-спаны и их raw cache identity сохраняются.

### Проверка активации и отката на одноразовой БД

Регрессионный сценарий самостоятельно запускает отдельный PostgreSQL на
случайном loopback-порту и удаляет кластер после теста.

```bash
(cd backend && .venv/bin/python -m pytest -q -rs tests/test_n13.py)
```

Команды оператора ниже используют одноразовую БД, заданную переменными
`CVFIT_TEST_PG_*`. Пользователь и база должны существовать в тестовом кластере
с pgvector. Для backfill заполненной тестовой базы нужен сохранённый
`raw_payload` каждой вакансии и локальный комплект моделей. `CVFIT_TEST_DB`
должна указывать на выделенную БД пилота.

```bash
test -n "$CVFIT_TEST_PG_PORT" && test -n "$CVFIT_TEST_DB" && test -n "$CVFIT_TEST_PG_USER"
(
  set -e
  cd backend
  export APP_ENV=test DB_MODE=external POSTGRES_HOST=127.0.0.1
  export POSTGRES_PORT="${CVFIT_TEST_PG_PORT:?}" POSTGRES_DB="${CVFIT_TEST_DB:?}"
  export POSTGRES_USER="${CVFIT_TEST_PG_USER:?}" POSTGRES_PASSWORD="${CVFIT_TEST_PG_PASSWORD:-}"
  export COLLECTOR_ENABLED=false ML_NER_THREADS=2
  export ML_NER_PYTHON="$PWD/.venv-ner/bin/python" ML_NER_PATH="$PWD/../models/gliner-n13"
  export ML_BI_ENCODER_PATH="$PWD/../models/user2-base"
  export ML_CROSS_ENCODER_PATH="$PWD/../models/mmarco-mMiniLMv2-L12-H384-v1"
  export ML_MANIFEST_PATH="$PWD/../models/manifest.json"
  export MONITORING_REFERENCE_PATH="${CVFIT_TEST_REFERENCE_PATH:?}"
  .venv/bin/python -m app.db.migrate
  .venv/bin/python -m app.bootstrap.pipeline_n13 plan
  .venv/bin/python -m app.bootstrap.pipeline_n13 backfill --limit 113
  # Активация рассчитана на уже заполненный пилот, целиком умещающийся в лимит 113.
  .venv/bin/python -m app.bootstrap.pipeline_n13 activate --parity-report "${CVFIT_TEST_PARITY_REPORT:?}"
  # Применимо к NER-only смене при том же энкодере и scorer.
  .venv/bin/python -m app.bootstrap.pipeline_n13 rollback --pipeline-id "${CVFIT_TEST_PREVIOUS_PIPELINE_ID:?}"
)
```

Миграция 0005 добавляет nullable JSONB `vacancy_requirement.review`. Старые
строки Frida/N13 продолжают читаться с пустым диагностическим полем. При
откате pipeline колонка остаётся в БД. Снятие самой миграции требует
возврата предыдущего кода и резервной копии либо отдельного согласованного
DDL с удалением колонки и записи о миграции. Рекомендации и покрытие
инвалидируются транзакционно при смене активного pipeline. Для одинакового
`date_modify` при записи выигрывает более позднее наблюдение импорта. При
одинаковых часах внутри пакета используется первая запись, между пакетами —
последняя успешная запись. Если анализ, который импорт собирался
переиспользовать, успел измениться, пакет можно повторить с новым чтением
состояния. Курсор импорта продвигается только после успешной записи.

### Независимая оценка после разрешения владельца

Проверьте freeze без доступа к закрытым файлам. Здесь и далее команды из корня.

```bash
backend/.venv/bin/python backend/scripts/evaluate_ner.py check-freeze \
  --freeze NER_FREEZE_MANIFEST.json --model models/gliner-n13 \
  --ner-python "$PWD/backend/.venv-ner/bin/python" --threads 4
```

После разрешения владельца укажите каталог восстановленных закрытых файлов.
Команда ожидает main 30, targeted 4 и all 34, а также проверяет, что all
является объединением. При наличии train используйте указанный аргумент для
отчёта о пересечениях. Каталог для результатов создаётся с правами 0700,
поэтому на файловых системах без Unix-прав используйте домашний каталог
с Unix-правами. Конечная директория запуска должна отсутствовать.

```bash
NER_ROOT="$(realpath ../NER)"
NER_EVAL_BASE="$(mktemp -d "$HOME/ner-final-eval.XXXXXXXX")"
backend/.venv/bin/python backend/scripts/evaluate_ner.py final-eval \
  --freeze NER_FREEZE_MANIFEST.json --model models/gliner-n13 \
  --ner-python "$PWD/backend/.venv-ner/bin/python" --threads 4 \
  --final-dir "$NER_ROOT" --validation "$NER_ROOT/ner_validation.jsonl" \
  --audit-dev "$NER_ROOT/audit_dev_final_1832.jsonl" --train "$NER_ROOT/ner_train.jsonl" \
  --output "$NER_EVAL_BASE/run"
```

Проверка SHA и исходников выполняется перед чтением закрытых split.
Профиль фиксирует unweighted strict-метрики и хранит выборочные веса как
метаданные. Сохраняйте итоговые файлы локально под своим UID. Профиль
`development` того же скрипта принимает `--split validation` или
`--split audit_dev`, `--dataset` и при необходимости `--predictions` от
`verify_ner.py` для офлайн-разбора.
