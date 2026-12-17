# Assessment_of_cv_to_vacancy_fit

Курсовая работа по ТРПС: система интеллектуального анализа соответствия резюме требованиям
вакансии. Сервер — FastAPI, клиент — React/Vite, хранение — PostgreSQL 16 + pgvector.
Система поставляется одним репозиторием и запускается из корня одной командой Compose.
Нейросетевые артефакты лежат в `models/`, эталон вакансий — в `data/reference/`; соседние
проекты, хостовой Python и кэш Hugging Face для штатного запуска не нужны.

## Состав

| Каталог | Назначение |
|---|---|
| `backend/` | FastAPI, модели, импорт, мониторинг, миграции, тесты |
| `frontend/` | React-клиент, nginx и проксирование `/api` |
| `models/` | локальные веса трёх моделей и `manifest.json` |
| `data/reference/` | неизменяемый эталон 20 000 вакансий и manifest |
| `data/demo/` | демонстрационные JSON (`initial.json`, `incremental-shift.json`) |
| `ml/`, `collector/`, `monitoring/`, `deploy/` | настройки подсистем, Compose-overlays, backup/restore |
| `docs/` | ТЗ и инструкция по N13 |

## Сценарии запуска

### Общая подготовка

1. Откройте терминал в корне репозитория. Для запуска нужны Docker Engine с Compose v2,
   Python 3 для подготовки файлов и около 8 ГБ оперативной памяти.

   ```bash
   docker compose version
   python3 backend/scripts/configure.py
   ```

   Скрипт создаёт отсутствующие файлы из `*.example`, генерирует пароль при создании
   `deploy/db.env` и сохраняет уже заполненные файлы.
2. Подготовьте веса трёх моделей и эталон вакансий по [инструкции по доставке артефактов](models/README.md).
   Команды ниже используют штатные каталоги `MODELS_DIR=./models` и `DATA_DIR=./data`
   из корневого `.env`. Файлы должны быть доступны для чтения пользователю контейнера.

   ```bash
   python3 backend/scripts/download_models.py --verify
   ls -lh data/reference/{manifest.json,vacancies.jsonl.gz,selection.jsonl,features.jsonl.gz}
   ```

3. Откройте `nano backend/.env` и заполните реквизиты SMTP у своего почтового провайдера.
   Пример для SSL на порту 465. Для STARTTLS задайте `SMTP_SECURITY=starttls` и порт провайдера.
   Backend проверяет наличие `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD` и `SMTP_FROM` при запуске.

   ```dotenv
   EMAIL_BACKEND=smtp
   SMTP_HOST=smtp.example.org
   SMTP_PORT=465
   SMTP_SECURITY=ssl
   SMTP_USER=mailer@example.org
   SMTP_PASSWORD=
   SMTP_FROM=mailer@example.org
   ```

   Укажите пароль или пароль приложения, который выдал почтовый провайдер, в `SMTP_PASSWORD`.
   Для входа в панель администратора задайте в том же файле `ADMIN_EMAIL` и `ADMIN_PASSWORD`.
   В локальных сценариях их можно оставить пустыми. В серверном сценарии оба поля обязательны.
4. Выберите один из сценариев ниже. Редактируйте указанные строки в существующих файлах
   и оставляйте остальные значения из шаблонов. При переключении сценария на одной машине
   выполните `docker compose down` со старыми настройками перед редактированием файлов.
   Эта команда сохраняет именованные тома.

Во всех сценариях готовность проверяется по `/api/v1/status`. Дождитесь
`"matching_ready": true`. Пока идёт первичная подготовка, ответ показывает фазу и прогресс.
Если запуск прервался, посмотрите поле `error` и журнал backend.

### 1. Локально с БД в контейнере

1. Откройте `nano .env` и задайте параметры локального запуска.

   ```dotenv
   COMPOSE_PROJECT_NAME=cvfit
   COMPOSE_FILE=docker-compose.yml:deploy/compose.local.yml
   APP_ENV=dev
   PUBLIC_BASE_URL=http://127.0.0.1:8080
   FRONTEND_PORT=8080
   ```

2. Откройте `nano deploy/db.env` и проверьте настройки базы. В `POSTGRES_PASSWORD` оставьте
   пароль, сгенерированный скриптом. Если том уже инициализирован, используйте реквизиты
   этого тома. При повторном запуске PostgreSQL берёт их из сохранённой базы.

   ```dotenv
   POSTGRES_HOST=db
   POSTGRES_PORT=5432
   POSTGRES_DB=vacancies
   POSTGRES_USER=vacancies
   DB_AUTO_MIGRATE=true
   ```

3. В `backend/.env` задайте `COOKIE_SECURE=false` для локального HTTP. В `collector/.env`
   задайте настройки импорта демонстрационных вакансий.

   ```dotenv
   COLLECTOR_SOURCE=json
   COLLECTOR_ENABLED=true
   INITIAL_VACANCIES_PATH=/data/demo/initial.json
   INCREMENTAL_VACANCIES_DIR=/data/input/incremental
   ```

4. Запустите сервисы из корня репозитория. Клиент будет доступен по адресу
   `http://127.0.0.1:8080`.

   ```bash
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps
   curl -fsS http://127.0.0.1:8080/api/v1/status
   docker compose logs --tail=100 backend
   ```

   После успешного первого запуска с пустым томом и без файлов для дополнительного
   импорта в таблице `vacancy` будет 30 вакансий. Проверить число можно после готовности подбора.

   ```bash
   docker compose exec -T db sh -c 'psql -X -v ON_ERROR_STOP=1 \
     -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT count(*) FROM public.vacancy;"'
   ```

### 2. На сервере с контейнерной БД, HTTPS и резервными копиями

1. Направьте DNS-запись своего домена на сервер. Откройте входящий доступ к
   TCP-портам 80 и 443 для Caddy и убедитесь, что их не занимают другие сервисы.
   В `nano .env` задайте серверный режим и подставьте свой домен и контакт ACME.

   ```dotenv
   COMPOSE_PROJECT_NAME=cvfit-server
   COMPOSE_FILE=docker-compose.yml:deploy/compose.server.yml
   APP_ENV=production
   PUBLIC_BASE_URL=https://cvfit.example.org
   DOMAIN=cvfit.example.org
   ACME_EMAIL=operator@example.org
   ```

2. В `deploy/db.env` задайте `POSTGRES_HOST=db`, `POSTGRES_PORT=5432`,
   `POSTGRES_DB=vacancies`, `POSTGRES_USER=vacancies` и `DB_AUTO_MIGRATE=true`.
   На новом сервере оставьте сгенерированный `POSTGRES_PASSWORD`.
3. В `backend/.env` оставьте рабочие настройки SMTP из общей подготовки и включите
   HTTPS-cookie. Подставьте адрес администратора и уникальный пароль длиной минимум
   12 символов. Случайный пароль можно сгенерировать командой `openssl rand -hex 24`.

   ```dotenv
   COOKIE_SECURE=true
   ADMIN_EMAIL=admin@example.org
   ADMIN_PASSWORD=
   ```

4. В `collector/.env` включите сбор из API «Работа России». Интервал должен быть
   от 1 до 2880 минут. Первый запуск на пустой БД выполняет полный сбор из API,
   поэтому его длительность и количество загруженных вакансий зависят от источника.

   ```dotenv
   COLLECTOR_SOURCE=api
   COLLECTOR_ENABLED=true
   COLLECTOR_INCREMENTAL_INTERVAL_MIN=2880
   COLLECTOR_FULL_RUN_TIME=03:00
   ```

5. В `deploy/backup.env` проверьте время, часовой пояс и число сохраняемых копий.
   Путь `/backups` соответствует именованному тому в Compose.

   ```dotenv
   BACKUP_TIME=02:00
   BACKUP_TIMEZONE=Europe/Moscow
   BACKUP_RETENTION=7
   BACKUP_DIR=/backups
   ```

6. Запустите сервисы и проверьте HTTPS. Подставьте свой домен в команду `curl`.
   После готовности приложения выполните пробное резервное копирование.

   ```bash
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps
   curl -fsS https://cvfit.example.org/api/v1/status
   docker compose logs --tail=100 backend proxy backup
   docker compose exec -T backup sh /opt/backup/backup.sh once
   docker compose exec -T backup ls -l /backups
   ```

## Настройки

Владение файлами не дублируется: пароль БД и пороги заданы в одном месте.

| Файл | Содержимое |
|---|---|
| `.env` | `COMPOSE_PROJECT_NAME`, `COMPOSE_FILE`, `APP_ENV`, `PUBLIC_BASE_URL`, порты, образы, `MODELS_DIR`, `DATA_DIR`, `DOMAIN`, `ACME_EMAIL` |
| `deploy/db.env` | реквизиты PostgreSQL, пул, миграции, HNSW |
| `deploy/backup.env` | время, retention, каталог и часовой пояс backup |
| `backend/.env` | SMTP, сессии/cookies, администратор, лимиты, таймауты резюме |
| `ml/.env` | пути/размерности/окна/batch моделей, лимиты подбора и пороги покрытия |
| `collector/.env` | API/JSON источник, расписание, batch, retry |
| `monitoring/.env` | эталон, минимумы выборок, PSI/AUC/KS, окно отклика |

`.env` и `*.env` с секретами игнорируются Git; шаблоны `*.env.example` — нет. В production
обязательны пароль БД, `COOKIE_SECURE=true`, HTTPS `PUBLIC_BASE_URL`, API-сбор не реже
48 часов и уникальный `ADMIN_PASSWORD` длиной не менее 12 символов.

Candidate Retrieval применяет фильтры к обоим каналам, объединяет Top-200 Dense и Top-200 BM25
по Weighted RRF и передаёт до 100 вакансий на оценку покрытия. Chunk Retrieval выбирает до трёх
чанков данного резюме на требование. Подбор сохраняет итоговую сортировку по покрытию.
После изменения эксплуатационных параметров в `ml/.env` пересоздайте контейнер
командой `docker compose up -d --force-recreate backend` и запустите новый подбор.
Смена pipeline на заполненной БД требует явной активации.

## Модели и эталон

- `deepvk/USER2-base` — 768 измерений, masked mean pooling и L2. Dense использует вход до 512
  токенов с префиксом и специальными токенами. Чанки используют окно до 256 контентных токенов
  и целевое перекрытие 64 токена. Поиск вакансий использует R03 из названия и обязанностей.
- `GLiNER N13` — FP32 ONNX на CPU. Получает исходные `requirements` и `skills`.
  Кеширует типизированные спаны полного входа. Для подбора и карточки вакансии
  точные повторы образуют одно логическое требование со всеми исходными позициями.
- `FRIDA4-07` — Cross-Encoder ONNX FP32. По локальному замеру используются 6 потоков CPU, батч до 2 пар и сортировка пар по длине. Параметры настраиваются через `ML_FRIDA_*`.
  Выбирает один из четырёх классов покрытия для каждой пары. Из оценок чанков
  берётся лучший класс по порядку «покрыто», «частично», «не покрыто», «не поддаётся оценке».
  Последний класс исключается из расчёта процента. mMARCO доступен для отката.
- Эталон — 20 000 вакансий запуска `8b001c18-dd71-4128-bf37-82e8f009f08e`,
  `reference_id=trudvsem-20000-66d729a0f8051cbb`, снимок `2026-10-19T19:26:44Z`.

Скачивание публичных файлов, проверка hashes, упаковка приватной NER и ограничения качества
описаны в [models/README.md](models/README.md). При старте модели загружаются офлайн, hashes
сверяются, несовместимая размерность останавливает запуск с понятной ошибкой.
Пустая БД инициализируется штатным стартом. Для заполненной БД смена модели требует
подготовки и явной активации. Требования, эмбеддинги вакансий и векторы требований
переиспользуются по собственным ключам. Команды для действующей БД, включая пробный
пересчёт и откат, приведены в [инструкции N13](docs/ner-n13-operations.md). Профиль ручного сбора и результаты проверки описаны
в [отчёте интеграции Retrieval](RETRIEVAL_INTEGRATION_REPORT.md).

## Демонстрация

1. `data/demo/initial.json` — первоначальный импорт 30 вакансий (реальный формат источника).
2. Положите `data/demo/incremental-shift.json` в `data/input/incremental/` и нажмите
   «Запустить сбор» в `/admin/collection` (или дождитесь таймера). Второй файл проходит те же
   модели; повторная загрузка того же checksum не создаёт дублей.
3. Дрейф: `/admin/drift` за период, `/admin/drift/data|model|feedback`. Сдвиг демонстрационных
   данных виден при достаточных выборках; при 30 вакансиях разделы честно показывают
   `insufficient_data`/`reference_missing`, а не выдуманные нули.
4. Зарегистрируйте пользователя, подтвердите почту, загрузите PDF/DOCX до 5 МБ и запустите
   подбор. В карточке — требования, цитата и один из трёх статусов.

Полный сценарий и типовые ошибки — в [docs/integration/README.md](docs/integration/README.md).

## Администрирование

`/admin/collection`, `/admin/speed`, `/admin/drift` доступны только роли `admin`; соискатель
получает 403 и на прямые запросы `/api/v1/admin/*`. Администратор создаётся идемпотентно из
`ADMIN_EMAIL`/`ADMIN_PASSWORD` и не пересоздаётся при рестарте. Явная смена пароля:
`cd backend && .venv/bin/python -m scripts.set_password --email <адрес>`; команда закрывает сессии.

## Резервные копии

```bash
# разовый backup в том, смонтированный в /backups сервисом backup
docker compose exec -T backup sh /opt/backup/backup.sh once
# восстановление ТОЛЬКО в новую БД (не поверх рабочей)
docker compose exec -T backup sh /opt/backup/restore.sh /backups/archive.dump cvfit_restore
```

Сервис `backup` в серверном overlay делает ежедневный `pg_dump` в custom-формате, проверяет
читаемость, публикует файл атомарно и хранит 7 успешных копий (настраивается). Restore
создаёт явно названную новую БД, проверяет архив и печатает количество вакансий и пользователей.
Подставьте имя своего архива вместо `archive.dump`.
Копии содержат персональные данные и не публикуются веб-сервером.

## Проверки

```bash
cd backend
make install     # создаёт .venv, устанавливает зависимости через pip
make verify      # стиль, форматирование и типы

cd ../frontend
npm ci
npm run typecheck && npm run lint && npm run build
```

Для ручной установки из `backend/` в активном окружении используйте `python -m pip install -r requirements.txt`
(или `requirements-dev.txt` для разработки). PyTorch устанавливается в CPU-сборке.

CI проверяет стиль и типы backend и frontend, а также собирает клиент.

## Известные ограничения

- Кросс-энкодер `mmarco-mMiniLMv2` обучен релевантности, а не трём статусам выполнения
  требований. Предварительная калибровка (15 ручных пар) показывает пересечение классов;
  пороги 0.45/0.75 не откалиброваны. См. [docs/models/calibration.md](docs/models/calibration.md).
- Резюме не прогоняется через NER: для подбора нужны только фрагменты и embedding.
  NER остаётся частью обработки вакансий, где извлекаются требования.
- Эталон содержит только вакансии. Отдельные эталоны резюме, оценок и отклика не выдумываются:
  без подключённых артефактов соответствующие разделы показывают причину отсутствия данных.
- Публичный HTTPS требует реального домена, DNS и открытых портов 80/443; локально проверены
  конфигурация Compose/Caddy и cookie/forwarded-заголовки, но не выпуск сертификата.

## Документация

- [Сценарии запуска](#сценарии-запуска) — настройки `.env`, команды Compose и проверка готовности.
- [docs/integration/IMPLEMENTATION_REPORT.md](docs/integration/IMPLEMENTATION_REPORT.md) — фактические
  результаты, измерения и внешние препятствия.
- [docs/integration/REPOSITORY_CLEANUP_INSTRUCTION.md](docs/integration/REPOSITORY_CLEANUP_INSTRUCTION.md) —
  исходное задание (выполнено).
- [docs/ТЗ_Система_подбора_вакансий.pdf](docs/ТЗ_Система_подбора_вакансий.pdf) — техническое задание.
