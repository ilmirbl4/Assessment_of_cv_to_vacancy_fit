# N0 и N1. Выделение требований из вакансий

**Дата прогона** — 4 декабря 2026 г.

**Ревизия приложения** — `832ceddbe2a3dd6d3890750d3dc461c96932a49b`.

**Результат** — на 40 вакансиях F1 вырос с **48,25% до 73,31%** у N1 с фильтром обязанностей. Precision выросла с 34,93% до 68,68%, Recall — с 77,99% до 78,62%. Фильтр убрал 172 ложных выделения в обязанностях и сохранил все 9 точных совпадений N0 в этом поле. Базовые правила N1 без фильтра обязанностей дали F1 **48,92%**.

## Конфигурация

| Режим | Что запустили |
| --- | --- |
| `N0` | Штатный `FridaRequirementExtractor` из приложения. Оба поля, текущий BIO-декодер, фильтр сущностей из символов и текущие правила желательности |
| `N1` | Те же веса и оба поля. Обрезка краевых разделителей и маркеров желательности, фильтр одиночных союзов и фрагментов без букв, восстановление границ `C++`, `C#`, `.NET`, `1С` при совпадении с частью уже выделенного навыка. Желательность по части пункта и заголовку. Учёт «желателен», «будет преимуществом», отрицания опыта и явной обязательности |
| `N1-duties` | N1 с фильтром обязанностей. Оставляет кандидатов из частей текста с явным сигналом требования или из выделенной секции требований. Секции условий и обязанностей сбрасывают наследование |
| `N1-req` | N1 с пустым полем «Обязанности» на входе модели. Оценивали по полному эталону обоих полей |

Инференс шёл в одноразовых контейнерах без сети на том же образе, что и действующий локальный стенд. Сверены SHA-256 кода извлекателя, декодера, нормализации, настроек и весов между стендом и рабочей копией. Проверенные настройки NER со стенда — окно 512 токенов, перекрытие 128, батч 8, 2 потока PyTorch, CPU. Версия нормализации `ner-text-2026-11-12-v1`. N1 менял декодирование только в процессе эксперимента. Веса и токенизатор во всех режимах одинаковые.

- Веса `rubert-mini-frida-ner`, экспорт `checkpoint-1690`. SHA-256 `8797cf2fcc2b7e3b6aaff4381daad716e311ba7bacf797cd839edea1fa328a3c` совпал с исходным чекпойнтом в `../vacancies_eda/output/`.
- Токенизатор `tokenizer.json` — `ce51cde5df60ecb167abec4c90db11360482150628f7a91f3e316df6d6ff6f6f`. Идентификатор извлекателя N0 — `91cbbac02d01ab01389b0b1b872d42d88eab49d94b285e8c20eccacd768aadc7`.
- SHA-256 экспериментальных правил — `769cfa3583003db02f434eb58ef625b1a86221241586a31970664f1f85986214`. Правила зафиксированы после dev, до просмотра прогнозов на реальных и отложенных синтетических вакансиях.

## Данные и оценка

| Набор | Состав | Эталонных сущностей |
| --- | --- | --- |
| Dev | 18 синтетических вакансий `D01–D18` для настройки и выбора варианта N1 | 34 |
| Реальные вакансии | Все 40 строк `split=test` из `../vacancies_eda/results/annotation_pack.jsonl`, в порядке файла `R01–R40` | 159, из них 13 в обязанностях |
| Отложенная синтетика | 12 вакансий `S01–S12` с короткими навыками, желательностью, пустыми полями и смешанными секциями | 19 |
| Регрессия | Юрисконсульт с текстом «желателен опыт работы» из снимка `data/reference`, `b8e70230-ef73-11f0-9535-877db9a256ca` | 1 |

Старый `ner.jsonl` помечен `source=manual`, но содержит `annotator=claude-fable-5-2` во всех 120 строках. В локальном экспорте Label Studio 120 задач имеют `predictions` и 0 задач имеют подтверждённые `annotations`. Кроме того, прежняя инструкция размечает профильные обязанности как навыки. Для этого прогона Codex заново разметил оба нормализованных поля по плану N0/N1 до просмотра прогнозов. Обычные должностные функции исключены из эталона, а явно сформулированные условия для кандидата включены. В метках сохранены требования к уровню и стажу. Обобщённое «образование» без уровня или специальности пропускалось. Стаж с указанием предметной области размечался одним `EXPERIENCE`. Эталон пилотный. Проверки разметчиком-человеком и оценки согласия разметчиков пока нет.

Все 40 реальных ID есть в списке из 1 447 исключений. Сверены `llm_queue.jsonl` (4 001 строка) и `ner_llm.jsonl` (2 732 строки, источник обучения в `ner.ipynb`). Ни один из 40 ID, их полных нормализованных текстов и заполненных кодов работодателя в этих файлах не встретился. В обоих файлах также нет ID из списка исключений. Код RAG по умолчанию исключает `test` из примеров в промптах, а режим `all` его разрешает. Исторический режим всех поданных промптов и сквозное разделение по семействам похожих шаблонов не подтверждены.

Критерий exact-span — совпали вакансия, поле, обе границы `[start, end)` и тип. Micro рассчитан по суммарным TP/FP/FN. Macro F1 усредняет классы с эталонными сущностями, включая F1=0 при полном пропуске класса. Нулевой знаменатель обозначен «н/о». Флаг `is_preferred` проверен отдельно на совпавших сущностях. Эталон и прогнозы прошли проверку координат и дословности цитат. Каждый режим повторён трижды с проверкой равенства предсказаний.

## Результаты

### Dev · 18 синтетических вакансий

| Режим | TP | FP | FN | Micro P | Micro R | Micro F1 | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N0 | 23 | 20 | 11 | 53,49% | 67,65% | 59,74% | 61,48% |
| N1 | 25 | 15 | 9 | 62,50% | 73,53% | 67,57% | 64,84% |
| N1-duties | 25 | 8 | 9 | 75,76% | 73,53% | 74,63% | 68,06% |
| N1-req | 20 | 8 | 14 | 71,43% | 58,82% | 64,52% | 51,89% |

Для основной проверки выбран `N1-duties` по наибольшему micro F1 на dev. В этом варианте фильтр сохранил все 4 совпадения N0 в обязанностях и снизил FP в этом поле с 10 до 3.

### Основной прогон · 40 реальных вакансий

| Режим | TP | FP | FN | Micro P | Micro R | Micro F1 | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N0 | 124 | 231 | 35 | 34,93% | 77,99% | 48,25% | 63,12% |
| N1 | 125 | 227 | 34 | 35,51% | 78,62% | 48,92% | 64,65% |
| N1-duties | 125 | 57 | 34 | 68,68% | 78,62% | 73,31% | 71,71% |
| N1-req | 117 | 50 | 42 | 70,06% | 73,58% | 71,78% | 67,11% |

| Поле | Режим | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| requirements | N0 | 115 | 52 | 31 | 68,86% | 78,77% | 73,48% |
| requirements | N1 | 116 | 50 | 30 | 69,88% | 79,45% | 74,36% |
| requirements | N1-duties | 116 | 50 | 30 | 69,88% | 79,45% | 74,36% |
| requirements | N1-req | 117 | 50 | 29 | 70,06% | 80,14% | 74,76% |
| duties | N0 | 9 | 179 | 4 | 4,79% | 69,23% | 8,96% |
| duties | N1 | 9 | 177 | 4 | 4,84% | 69,23% | 9,05% |
| duties | N1-duties | 9 | 7 | 4 | 56,25% | 69,23% | 62,07% |
| duties | N1-req | 0 | 0 | 13 | н/о | 0,00% | 0,00% |

Режим `N1-req` убрал все ложные срабатывания в обязанностях и потерял все 13 эталонных сущностей из этого поля. В том числе потерял 9 условий, найденных `N1-duties`. У `N1-duties` 23 из 34 пропусков имеют пересечение с прогнозом того же класса при несовпадении границ, 4 пересекаются только с прогнозом другого класса, у 7 пересечения нет.

| Класс | Эталон | N0 TP / FP / FN | N0 F1 | N1-duties TP / FP / FN | N1-duties F1 |
| --- | --- | --- | --- | --- | --- |
| HARD_SKILL | 50 | 33 / 203 / 17 | 23,08% | 33 / 32 / 17 | 57,39% |
| SOFT_SKILL | 69 | 63 / 12 / 6 | 87,50% | 63 / 10 / 6 | 88,73% |
| EXPERIENCE | 11 | 10 / 2 / 1 | 86,96% | 10 / 2 / 1 | 86,96% |
| EDUCATION | 12 | 8 / 7 / 4 | 59,26% | 9 / 6 / 3 | 66,67% |
| CERTIFICATE | 17 | 10 / 7 / 7 | 58,82% | 10 / 7 / 7 | 58,82% |
| LANGUAGE | 0 | 0 / 0 / 0 | н/о | 0 / 0 / 0 | н/о |

Для `LANGUAGE` в основной выборке 0 эталонных сущностей, для `EXPERIENCE` и `CERTIFICATE` объёмы небольшие. Общий прирост зависит от принятого правила для должностных функций и состава выборки.

#### Флаг желательности и ложные срабатывания

| Режим | Верный флаг среди точных совпадений | Верно указанная желательность среди совпавших желательных | Вакансии с FP | Вакансии без эталонных сущностей с FP |
| --- | --- | --- | --- | --- |
| N0 | 121/124 | 1/4 | 40/40 | 3/3 |
| N1 | 124/125 | 4/4 | 40/40 | 3/3 |
| N1-duties | 124/125 | 4/4 | 20/40 | 1/3 |
| N1-req | 117/117 | 2/2 | 20/40 | 1/3 |

Из четырёх эталонных желательных требований N0 верно пометил одно. `N1-duties` верно пометил четыре и добавил один лишний флаг к совпавшей сущности. В `R03` условие об образовании ошибочно стало желательным, потому что маркер «будет являться преимуществом» относился к следующему условию об обучении в той же фразе.

#### Неопределённость эффекта

| Режим против N0 | Δ Precision, п. п. | Δ Recall, п. п. | Δ F1, п. п. |
| --- | --- | --- | --- |
| N1 | 0,58 [0,09; 1,27] | 0,63 [0,00; 1,94] | 0,67 [0,09; 1,53] |
| N1-duties | 33,75 [27,19; 41,09] | 0,63 [0,00; 1,94] | 25,06 [20,60; 29,95] |
| N1-req | 35,13 [28,57; 42,06] | -4,40 [-12,12; 1,82] | 23,53 [18,68; 28,22] |

В скобках — 95%-е интервалы парного percentile bootstrap по 40 вакансиям, 10 000 перевыборок, seed 42. Интервалы характеризуют разброс на этой выборке при зафиксированных метках.

### Отложенная синтетика · 12 вакансий

| Режим | TP | FP | FN | Micro P | Micro R | Micro F1 | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N0 | 11 | 15 | 8 | 42,31% | 57,89% | 48,89% | 43,52% |
| N1 | 11 | 14 | 8 | 44,00% | 57,89% | 50,00% | 45,74% |
| N1-duties | 11 | 7 | 8 | 61,11% | 57,89% | 59,46% | 48,33% |
| N1-req | 10 | 6 | 9 | 62,50% | 52,63% | 57,14% | 46,11% |

На коротких навыках `C++`, `C#`, `.NET`, `1С`, `R`, `Go` и `SQL` на dev совпало 6 из 12 у N0 и 8 из 12 у `N1-duties`. На отложенной синтетике оба режима нашли 3 из 7. В `D02` N1 восстановил `C++` из «C++,» и `.NET` из «NET», а в `D17` удалил одиночное «и» и сохранил все пять коротких навыков. В `S02` оба варианта оставили один спан «NET и C++», а `R` пропустили. В `S04` N1 удалил ложное требование из фразы «Опыт работы не требуется» и сохранил желательное знание Python.

На `D06` фильтр обязанностей убрал «Заполняет бракеражный журнал». На `D07` тот же фильтр сохранил «опыт ведения бракеражного журнала» из фразы «Необходим опыт ведения бракеражного журнала». В реальной `R21` он сохранил «1:С» из «Знание программы 1:С» и убрал четыре должностные функции. В `S05` ни N0, ни N1 не нашли «допуск к работам на высоте», а в `R13` требование к группе электробезопасности найдено фрагментами.

### Регрессия «Желателен опыт работы»

| Режим | Прогноз `EXPERIENCE` в требованиях | `is_preferred` | Ложных сущностей в обязанностях |
| --- | --- | --- | --- |
| N0 | «опыт работы», `[12, 23)` | false | 2 |
| N1 | «опыт работы», `[12, 23)` | true | 2 |
| N1-duties | «опыт работы», `[12, 23)` | true | 0 |
| N1-req | «опыт работы», `[12, 23)` | true | 0 |

### Задержка на 40 реальных вакансиях

| Режим | Три прогона, с | Медиана, мс/вак. | Пиковый RSS процесса, МиБ |
| --- | --- | --- | --- |
| N0 | 0,386 / 0,381 / 0,378 | 9,53 | 556,1 |
| N1 | 0,409 / 0,397 / 0,409 | 10,22 | 556,4 |
| N1-duties | 0,396 / 0,398 / 0,396 | 9,91 | 555,8 |
| N1-req | 0,193 / 0,143 / 0,138 | 3,56 | 503,2 |

Intel Core i5-9400F, Docker с лимитами 4 CPU и 6 ГиБ, Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.20.2, Tokenizers 0.23.3. Сначала прогрев на 8 вакансиях, затем три вызова штатной пакетной точки входа на всех 40. Миллисекунды — медиана времени прогона, делённая на размер набора. RSS включает модель и окружение Python. Замер относится к этапу NER, включая нормализацию и декодирование.

## Состояние проекта

Экспериментальный декодер запускался во временном каталоге. В рабочей ветке после эксперимента остался только этот отчёт.

## Воспроизведение

Исходники для воспроизведения приведены ниже. Для повторного прогона нужны локальный Docker-образ стенда и те же файлы вакансий. SHA-256 `annotation_pack.jsonl` — `431ef0f76a588e63a6777e69965874ba2c19ba2ae3c41a0da8bf0c9171f348d6`, `data/reference/vacancies.jsonl.gz` — `8ec804f6c7b666f3998c2adc1e95e8e02df6c01c9ed90be97123086617f522f5`. Контрольные суммы размеченного набора и правил проверяются перед запуском. Команды выполняются из корня проекта.

```bash
(
set -eu
experiment_dir="$(mktemp -d /tmp/cvfit-ner.XXXXXXXX)"
chmod 755 "$experiment_dir"
python3 - "$experiment_dir" <<'PYTHON'
import re
import sys
from pathlib import Path

target = Path(sys.argv[1])
report = Path("docs/testing/ner-n0-n1-results.md").read_text()
files = re.findall(r"^<!-- repro: ([\w.]+) -->\n```[^\n]*\n(.*?)^```$", report, re.M | re.S)
assert len(files) == 7
for name, content in files:
    (target / name).write_text(content)
PYTHON
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=backend python3 "$experiment_dir/prepare.py"
(
  cd "$experiment_dir"
  sha256sum -c <<'CHECKSUMS'
0aa9ea5b379748bd6e54ebccd1c532900114f03b2582b11ca267f6edcdad6326  data.json
769cfa3583003db02f434eb58ef625b1a86221241586a31970664f1f85986214  n1.py
CHECKSUMS
)
for split in dev real synthetic regression; do
  for mode in N0 N1 N1-duties N1-req; do
    bash "$experiment_dir/run.sh" "$split" "$mode" > "$experiment_dir/$split-$mode.json"
  done
done
python3 "$experiment_dir/metrics.py" dev real synthetic regression
)
```

<details>
<summary>Эталон и скрипты эксперимента</summary>

Каждая строка `labels.txt` содержит идентификатор вакансии, поле (`T` — требования, `D` — обязанности), метку и дословные цитаты. `+` отмечает желательное требование. Один идентификатор без полей означает пустой эталон. `prepare.py` восстанавливает границы из нормализованных текстов и проверяет уникальность цитат.

#### `labels.txt`

<!-- repro: labels.txt -->
```text
R01
R02 T S|готовность к физическому труду|ответственность|внимательность
R03 D E|образование среднее 9-11 классов
R03 D C+|обучения по профессии
R04 T E|Высшее образование
R04 T X|Стаж работы 1-3 года
R05 T H|44-ФЗ|223-ФЗ|Гражданского кодекса РФ (в части регулирования договоров)|основы антикоррупционного законодательства|разработка закупочной документации|анализ заявок участников|подготовка отчётов в Единой информационной системе (ЕИС)|взаимодействие с электронными торговыми площадками|планирования, проведения процедур и контроля их исполнения|подготовка планов-графиков и технических заданий|работа с электронными площадками и ЕИС
R06 T E|высшее профессиональное (техническое) образование|среднее профессиональное (техническое) образование
R06 T X|стаж работы не менее одного года
R06 T H|ПК|Microsoft Office|Excel|Word|правил технической эксплуатации электроустановок потребителей|правил по охране труда при эксплуатации электроустановок|правил устройства электроустановок
R06 T S|дисциплинированность|ответственность
R07 T S|Ответственность в работе
R07 T C|санитарной книжки
R08 T E|образование высшее
R08 T X|опыт работы инженером КИПиА от 2х лет
R08 T H|наладки и ремонта автоматизированных систем
R09 T X+|опыт работы в должности пекаря
R10 T H|составление психолого-педагогических заключений|психологическая диагностика|содействие развитию личности, талантов, способностей
R10 T S|Коммуникабельность|инициативность|ответственность|добросовестность|саморазвитие|обучаемость
R11 T S|работать в команде|исполнительность|дисциплинированность
R12 T X|Опыт работы на паровых котлах
R12 T S|Ответственность|соблюдение трудовой дисциплины
R13 T E|Среднее профессиональное
R13 T C|соответствующую подготовку по специальности
R13 D C|квалификационную группу по электробезопасности не ниже второй|допуск к эксплуатации СИЗ
R14 T E|Образование высшее или среднее профессиональное по профилю работы
R14 T H|основ общей, аналитической, физической и органической химии|основ газо-жидкостной, газовой и высокоэффективной жидкостной хроматографии|ПК|работать с нормативными документами
R15
R16 T X|опыта работы по профессии
R16 T H|работать на персональном компьютере|1С
R17 T S|Ответственность|исполнительность|внимательность
R18 T S|Пунктуальность|дисциплинированность|ответственность|коммуникабельность
R19 T S|Коммуникабельность|стрессоустойчивость|вежливость|дисциплинированность
R20 T E|Высшее педагогическое (или профильное) образование
R20 T H|методики преподавания|возрастной психологии
R20 T S|Ответственность|коммуникабельность|любовь к детям
R20 T C|медицинской книжки|справки об отсутствии судимости
R21 T S|Коммуникабельность|дисциплинированность
R21 D H|1:С
R22 T H|принципов работы различных типов машин для литья под давлением|читать технические чертежи и конструкторскую документацию|работы с контрольно-измерительными приборами|основ металлургии: свойств металлов и сплавов, процессов литья
R22 T S|Ответственность|внимательность
R23 T E|образование профильное, не ниже среднего специального
R23 T C|IV разряд и выше по электробезопасности
R23 T X|опыт работы в аналогичной должности от 1 года
R24 D E|экономическое или банковское образование
R24 D X+|опыт работы в банковской сфере
R24 D H|техник продаж
R24 D S|клиентоориентированность|работа в команде
R25 T E|ехническое образование
R25 T C|Разрешение на работу с погрузчиком|Права категории В,С|Удостоверение тракториста-машиниста
R25 T H|узлов и механизмов трактора и навесной техники|сфер применения трактора и назначение приспособлений для работы|Навыки механика|устранять неисправности
R26 T H|Четкое соблюдений труда и техники безопасности во твремя работы
R27 T C|А.1. Основы промышленной безопасности|Б.7.1Эксплуатация (включая техническое обслуживание, техническое диагностирование, текущий ремонт) сетей газораспределения и газопотребления|Б.8.1.5. Эксплуатация опасных производственных объектов, на которых используются котлы и их трубопроводы с органическими и неорганическими теплоносителями
R27 T H|Правила по охране труда при эксплуатации электроустановок промышленных потребителей (ПОТЭЭУ)
R28 T S|Доброжелательность и вежливость в общении с людьми|готовность помогать людям|Желание работать в команде|Ответственное отношение к делу|внимательность|дисциплинированность|Желание учиться и развиваться самому
R29 T S|Коммуникабельность|дисциплинированность|ответственность
R30 T X|Опыт работы в столовых от года
R30 T S|Трудолюбие|ответственность|аккуратность
R31
R32 T C|Справка об отсутствии судимости
R33 T H|организовывать разные виды деятельности|выстраивать партнерское взаимодействие с родителями
R34 T E|Образование: среднее
R34 T X|Опыт работы: не менее 1 года
R35 T S|коммуникабельность|дисциплинированность
R35 D C|сертификата или свидетельства об аккредитации специалиста по специальности «Ультразвуковая диагностика»
R36 T H|ПК|логопедический массаж|сенсорная интеграция
R36 T S|внимательность|отзывчивость|стрессоустойчивость|умение слушать|аналитический склад ума
R37 T C|водительское удостоверение категории В,С
R38 T S|Ответственность|коммуникабельность|стрессоустойчивость
R38 T H|приказов и методических рекомендаций по нозоологиям
R39 T S|Готовность к обучению|желание развиваться в профессии|работы в команде|Ответственное отношение к делу|дисциплинированность
R39 T X+|Опыт работы в сфере общественного питания
R40 T S|находить контакт с детьми, с родителями, с коллективами|Целеустремленность|ответственность|креативность
R40 D H|работать со сценической аппаратурой, со звуковым оформлением|подготовка и использование фонограмм музыкальных произведений для выступающих коллективов и артистов
RG01 T X+|опыт работы
D01 T X+|опыт работы
D02 T H|C++|.NET|1С|SQL
D03 T H+|Python
D03 T L+|Английский B2
D03 T H|SQL
D04 T H+|Docker
D04 T H|PostgreSQL
D05 T S|внимательность
D06
D07 D X|опыт ведения бракеражного журнала
D08 T C|водительское удостоверение категории С
D08 D C|удостоверение водителя погрузчика
D08 D X|опыт работы на складе от года
D09 T H|Git
D10
D11 T H+|Linux
D11 T H|Bash
D12 T E|Высшее химическое образование
D12 T L|английский на разговорном уровне
D13 T H|C#|Go
D13 D C|допуска по электробезопасности III группы
D14 T H|Docker
D14 T X+|опыт работы в распределённой команде
D15 T H|читать технические чертежи
D15 T X|опыт монтажа оборудования от трёх лет
D16
D17 T H|C++|C#|1С|.NET|R
D18 D E|среднее профессиональное образование
D18 D L|английский B1
S01 T E+|диплом о среднем профессиональном образовании
S01 T H|1С
S02 T H+|.NET|C++
S02 T H|R
S03 T L+|Немецкий B1
S03 T H+|C#
S03 T H|SQL
S04 T H+|Python
S05 T S|Грамотная речь
S05 D C|допуск к работам на высоте
S06
S07 T X|Опыт коммерческой разработки на Python от двух лет
S08 D X|опыт ведения первичной бухгалтерии от года
S09 T H+|Excel
S09 T H|Word
S10 T C|санитарной книжки
S10 T S|пунктуальность
S11
S12 T H+|Go
S12 T L|Английский C1
```

#### `synthetic.json`

<!-- repro: synthetic.json -->
```json
[
{"key":"D01","requirements":"Желателен опыт работы","duty":""},
{"key":"D02","requirements":"Владение C++, .NET, 1С и SQL","duty":"Подготавливает отчёты для отдела"},
{"key":"D03","requirements":"Желательно:\nPython\nАнглийский B2\nОбязательно:\nSQL","duty":""},
{"key":"D04","requirements":"Docker будет плюсом; PostgreSQL обязателен","duty":""},
{"key":"D05","requirements":"Опыт работы не требуется; внимательность обязательна","duty":""},
{"key":"D06","requirements":"","duty":"Заполняет бракеражный журнал"},
{"key":"D07","requirements":"","duty":"Необходим опыт ведения бракеражного журнала"},
{"key":"D08","requirements":"Нужно водительское удостоверение категории С","duty":"Управляет грузовым автомобилем. Требования: удостоверение водителя погрузчика; опыт работы на складе от года."},
{"key":"D09","requirements":"Не приветствуется работа с устаревшими инструментами; знание Git необходимо","duty":""},
{"key":"D10","requirements":"Требований нет","duty":""},
{"key":"D11","requirements":"Желательно знание Linux, но знание Bash обязательно","duty":""},
{"key":"D12","requirements":"Высшее химическое образование; английский на разговорном уровне","duty":"Проверка качества реактивов"},
{"key":"D13","requirements":"Знание C# и Go;","duty":"Читает технические схемы, наличие допуска по электробезопасности III группы обязательно"},
{"key":"D14","requirements":"Docker\nБудет преимуществом опыт работы в распределённой команде\nУсловия работы:\nУдобный график","duty":""},
{"key":"D15","requirements":"Умение читать технические чертежи; опыт монтажа оборудования от трёх лет","duty":"Обслуживание вентиляционных установок"},
{"key":"D16","requirements":"— ; …","duty":""},
{"key":"D17","requirements":"Знание C++; C#; 1С; .NET; R; и; или","duty":""},
{"key":"D18","requirements":"","duty":"Работа на участке. От кандидата требуется среднее профессиональное образование; английский B1. Мы предлагаем: премии за выпуск продукции."},
{"key":"S01","requirements":"Желательная квалификация: диплом о среднем профессиональном образовании; 1С обязательна","duty":"Формирует отчётность"},
{"key":"S02","requirements":"Владение .NET и C++ приветствуется; R обязателен","duty":""},
{"key":"S03","requirements":"Будет плюсом:\nНемецкий B1\nC#\nТребования к кандидату:\nSQL","duty":""},
{"key":"S04","requirements":"Опыт работы не требуется. Будет плюсом знание Python","duty":"Ведёт закупки"},
{"key":"S05","requirements":"Грамотная речь","duty":"Для кандидата обязателен допуск к работам на высоте; готовит материалы, выезжает на объекты"},
{"key":"S06","requirements":"","duty":"Принимает товар; размещает продукцию на стеллажах"},
{"key":"S07","requirements":"Опыт коммерческой разработки на Python от двух лет","duty":""},
{"key":"S08","requirements":"Требований нет","duty":"Обязанности: подготовка первичных документов. Требуемый опыт: опыт ведения первичной бухгалтерии от года."},
{"key":"S09","requirements":"Желательно владение Excel, но Word обязателен","duty":""},
{"key":"S10","requirements":"Наличие санитарной книжки и пунктуальность","duty":""},
{"key":"S11","requirements":"; —","duty":""},
{"key":"S12","requirements":"Go будет вашим преимуществом; Английский C1 обязателен","duty":""}
]
```

#### `prepare.py`

<!-- repro: prepare.py -->
```python
"""Rebuild the frozen experiment data from local source files and annotations."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

from app.ml.normalization import prepare_text

p = Path(__file__).parent
pack = Path('../vacancies_eda/results/annotation_pack.jsonl')
with pack.open() as file:
    rows = [json.loads(line) for line in file]
rows = [r for r in rows if r['split'] == 'test']
for i, row in enumerate(rows, 1):
    row['key'] = f'R{i:02}'
with gzip.open('data/reference/vacancies.jsonl.gz', 'rt') as file:
    vacancy = next(row for row in map(json.loads, file) if row['id'] == 'b8e70230-ef73-11f0-9535-877db9a256ca')
rows.append(dict(key='RG01', id=vacancy['id'], job_name=vacancy['job-name'],
                 requirements=vacancy['requirements'], duty=vacancy.get('duty'), split='regression'))
rows.extend(json.loads((p / 'synthetic.json').read_text()))
classes = dict(H='HARD_SKILL', S='SOFT_SKILL', X='EXPERIENCE', E='EDUCATION', C='CERTIFICATE', L='LANGUAGE')
labels = defaultdict(list)
for line in (p / 'labels.txt').read_text().splitlines():
    head, *quotes = line.split('|')
    key, *info = head.split()
    labels[key].extend((info, quote) for quote in quotes)
assert set(labels) == {row['key'] for row in rows}
for row in rows:
    _, fields, _ = prepare_text(row['requirements'], row['duty'])
    gold = []
    for (field, kind), quote in labels[row['key']]:
        field = 'requirements' if field == 'T' else 'duties'
        assert fields[field].count(quote) == 1, (row['key'], field, quote, fields[field])
        start = fields[field].index(quote)
        gold.append(dict(source_field=field, span_start=start, span_end=start + len(quote),
                         text=quote, type=classes[kind[0]], is_preferred=kind.endswith('+')))
    gold.sort(key=lambda e: (e['source_field'], e['span_start']))
    assert all(a['source_field'] != b['source_field'] or a['span_end'] <= b['span_start']
               for a, b in zip(gold, gold[1:])), (row['key'], gold)
    row['gold'] = gold
    row['normalized'] = fields
(p / 'data.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
```

#### `n1.py`

<!-- repro: n1.py -->
```python
"""Experimental decoder applied only within the offline N1 process."""

import re
from types import FunctionType

from app.ml import inference
from app.ml.normalization import norm_value

PREFERRED = re.compile(
    r"\b(?:желателен|желательн(?:а|ы|о|ое|ая|ые)|приветству(?:ется|ются)|"
    r"будет\s+(?:(?:вашим|являться)\s+)?(?:плюсом|преимуществом)|преимуществом будет)\b", re.I
)
NEGATIVE_PREFERENCE = re.compile(r"\bне\s+приветству(?:ется|ются)\b", re.I)
MANDATORY = re.compile(r"(?<!не )\b(?:обязателен|обязательн(?:о|а|ы)|обязательными)\b", re.I)
NO_EXPERIENCE = re.compile(
    r"\b(?:опыт(?: работы)?\s+не\s+(?:требуется|обязателен|нужен)|(?:можно\s+)?без\s+опыта)\b", re.I
)
REQUIREMENT_HEADER = re.compile(
    r"^(?:обязательные требования|требовани[ея](?: к кандидат(?:у|ам))?|требуемый опыт|"
    r"вам подойд[её]т вакансия, если у вас есть|обязательно)(?:\s*:\s*|$)", re.I
)
OTHER_HEADER = re.compile(
    r"^(?:условия(?: работы)?|обязанности|мы предлагаем|чем предстоит заниматься|базовый социальный пакет)"
    r"(?:\s*:\s*|$)", re.I
)
EXPLICIT = re.compile(
    r"\b(?:требовани[ея]|требуется|необходим(?:о|а|ы)?|долж(?:ен|на|ны)\s+иметь|"
    r"обязателен|обязательн(?:о|а|ы)|наличие|знани[ея]|владение|умение|навыки)\b", re.I
)
SPLIT = re.compile(r";\s*|,\s*(?:но|а вот)\s+|(?<=\.)\s+(?=[А-ЯЁA-Z])|\s+[-–—]\s+")
SHORT_TECH = re.compile(r"(?<![\w.+#])(?:c\+\+|c#|\.net|1[сc])(?![\w+#])", re.I)
JUNK = {"и", "или", "либо", "а", "но", "да", "нет", "и/или", "и т.д", "и т.п"}


class KeepMarkers:
    """Preserve BIO spans until the experimental code can trim their markers."""

    finditer = inference.MARKERS.finditer

    @staticmethod
    def search(_text):
        return None


def clauses(item):
    start = 0
    for boundary in SPLIT.finditer(item):
        yield start, boundary.start(), item[start:boundary.start()]
        start = boundary.end()
    yield start, len(item), item[start:]


def trim_span(text, start, end):
    stripped = text[start:end]
    for marker in PREFERRED.finditer(stripped):
        if not stripped[:marker.start()].strip(" ,:–—-"):
            start += marker.end()
            stripped = text[start:end]
            break
        if not stripped[marker.end():].strip(" ,:–—-"):
            end = start + marker.start()
            break
    while start < end and text[start] in " \t,;:–—":
        start += 1
    while end > start and text[end - 1] in " \t,;:–—":
        end -= 1
    return start, end


def postprocess(row, raw, guard_duties):
    text = row["model_text"]
    corrected = []
    for section in row["fields"]["source_fields"]:
        field = section["source_field"]
        origin = section["body_start_in_model_text"]
        entities = [e for e in raw if e["source_field"] == field]
        inherited = explicit_section = False
        for item_start, item_end in section["items"]:
            item = text[item_start:item_end]
            for left, right, clause in clauses(item):
                heading = clause.strip()
                preferred_heading = PREFERRED.fullmatch(heading.rstrip(":").strip())
                mandatory_heading = REQUIREMENT_HEADER.match(heading)
                if OTHER_HEADER.match(heading):
                    inherited = explicit_section = False
                if mandatory_heading:
                    inherited, explicit_section = False, True
                if preferred_heading:
                    inherited = explicit_section = True
                preferred = (inherited or bool(PREFERRED.search(clause))) and not MANDATORY.search(clause)
                permitted = not guard_duties or field != "duties" or explicit_section or bool(
                    EXPLICIT.search(clause) or PREFERRED.search(clause)
                )
                if not permitted or NEGATIVE_PREFERENCE.search(clause):
                    continue
                clause_start, clause_end = item_start + left, item_start + right
                for entity in entities:
                    if not clause_start <= origin + entity["span_start"] < clause_end:
                        continue
                    kind = entity["requirement_type"]
                    start, end = origin + entity["span_start"], origin + entity["span_end"]
                    start, end = trim_span(text, start, min(end, clause_end))
                    if kind == "HARD_SKILL":
                        for match in SHORT_TECH.finditer(clause):
                            a, b = clause_start + match.start(), clause_start + match.end()
                            if a <= start < end <= b:
                                start, end = a, b
                                break
                    quote = text[start:end]
                    if (not any(ch.isalpha() for ch in quote) or norm_value(quote) in JUNK
                            or PREFERRED.search(quote) or (kind == "EXPERIENCE" and NO_EXPERIENCE.search(clause))):
                        continue
                    if corrected and corrected[-1]["source_field"] == field and corrected[-1]["span_end"] > start - origin:
                        continue
                    corrected.append(entity | dict(span_start=start-origin, span_end=end-origin,
                                                   text=quote, is_preferred=bool(preferred)))
    inference.check_entities(row, corrected)
    return corrected


def configure_decoder(*, guard_duties):
    original = inference.decode
    raw_decoder = FunctionType(original.__code__, original.__globals__ | {"MARKERS": KeepMarkers},
                               original.__name__, original.__defaults__)

    def decode(row, offsets, word_ids, logits, labels=inference.LABELS):
        raw, diagnostics = raw_decoder(row, offsets, word_ids, logits, labels)
        return postprocess(row, raw, guard_duties), diagnostics

    return decode
```

#### `run.py`

<!-- repro: run.py -->
```python
import argparse
import importlib.metadata
import json
import platform
import resource
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from app.collector.normalizer import normalize
from app.config import Settings
from app.ml import inference
from app.ml.ner import FridaRequirementExtractor

p = Path(__file__).parent
parser = argparse.ArgumentParser()
parser.add_argument('split', choices=['dev', 'real', 'synthetic', 'regression'])
parser.add_argument('mode', choices=['N0', 'N1', 'N1-duties', 'N1-req'])
args = parser.parse_args()
data = json.loads((p / 'data.json').read_text())
prefix = dict(dev='D', real='R', synthetic='S', regression='RG')[args.split]
rows = [x for x in data if x['key'].startswith(prefix) and (args.split != 'real' or not x['key'].startswith('RG'))]
base_raw = dict(id='experiment', **{'job-name': 'NER experiment', 'vac_url': 'https://example.test/experiment',
                                  'creation-date': '2026-10-19', 'date_modify': '2026-10-19T13:40:00+0300'})
vacancies = []
for r in rows:
    raw = base_raw | dict(id=r.get('id',r['key']), requirements=r['requirements'],
                          duty='' if args.mode == 'N1-req' else r['duty'])
    vacancies.append(normalize(raw))

s = Settings()
extractor = FridaRequirementExtractor(s.ml_ner_path, s.ml_torch_threads, s)
decoder = inference.decode
if args.mode != 'N0':
    from n1 import configure_decoder
    decoder = configure_decoder(guard_duties=args.mode == 'N1-duties')

with patch.object(inference, 'decode', decoder):
    extractor.extract_many(vacancies[:8])
    timings = []
    first = None
    for _ in range(3):
        start = perf_counter()
        predictions = extractor.extract_many(vacancies)
        timings.append(perf_counter() - start)
        if first is None:
            first = predictions
        assert first == predictions

def serialize(prediction):
    return [asdict(item) | {'type': item.type.value} for item in prediction]

print(json.dumps(dict(mode=args.mode, split=args.split, model=extractor.version,
                      predictions={r['key']: serialize(pred) for r, pred in zip(rows, predictions, strict=True)},
                      time_seconds=timings, median_ms_per_vacancy=median(timings)*1000/len(rows),
                      rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      versions={name:importlib.metadata.version(name) for name in ('torch','transformers','tokenizers')},
                      python=platform.python_version()), ensure_ascii=False))
```

#### `run.sh`

<!-- repro: run.sh -->
```bash
#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd "$(dirname "$0")" && pwd)"
docker run --rm --network none --cpus 4 --memory 6g \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e ML_NER_PATH=/models/rubert-mini-frida-ner -e ML_MANIFEST_PATH=/models/manifest.json \
  -e ML_NER_MAX_TOKENS=512 -e ML_NER_OVERLAP=128 -e ML_NER_BATCH_SIZE=8 -e ML_TORCH_THREADS=2 \
  -e PYTHONPATH=/srv \
  --mount "type=bind,src=$PWD/models,dst=/models,readonly" \
  --mount "type=bind,src=$experiment_dir,dst=/experiment,readonly" \
  sha256:b3587e274914b381fa021c4c4bf36fdce0867d7cac20fe950ac5f3b2b2761cc9 \
  python /experiment/run.py "$@"
```

#### `metrics.py`

<!-- repro: metrics.py -->
```python
import json
import random
from collections import Counter
from pathlib import Path

p = Path(__file__).parent
rows = {r['key']: r for r in json.loads((p / 'data.json').read_text())}
KINDS = ('HARD_SKILL','SOFT_SKILL','EXPERIENCE','EDUCATION','CERTIFICATE','LANGUAGE')

def ratio(n, d):
    return n / d if d else None

def exact(e):
    return e['source_field'], e['span_start'], e['span_end'], e['type']

def match(gold, pred, field=None, kind=None):
    def group(ents):
        return Counter(exact(e) for e in ents if (field is None or e['source_field'] == field)
                       and (kind is None or e['type'] == kind))
    g,p = group(gold),group(pred)
    return sum((g & p).values()),sum((p - g).values()),sum((g - p).values())

def aggregate(ids, predictions, field=None, kind=None):
    t,p,n = map(sum,zip(*(match(rows[key]['gold'],predictions[key],field,kind) for key in ids),strict=True))
    return dict(tp=t,fp=p,fn=n,precision=ratio(t,t+p),recall=ratio(t,t+n),f1=ratio(2*t,2*t+p+n),support=t+n)

def report(path):
    out = json.loads(path.read_text())
    predictions = out.pop('predictions')
    good_pref = true_pref = pred_pref = correct = common = negatives = with_fp = negatives_with_fp = 0
    tech_good = tech_total = 0
    for key, pred in predictions.items():
        row = rows[key]
        for e in pred:
            assert 0 <= e['span_start'] < e['span_end'] <= len(row['normalized'][e['source_field']])
            assert e['text'] == row['normalized'][e['source_field']][e['span_start']:e['span_end']]
        gold_by_key = {exact(e):e for e in row['gold']}
        pred_by_key = {exact(e):e for e in pred}
        assert len(pred_by_key) == len(pred)
        g_pref = {k:e['is_preferred'] for k,e in gold_by_key.items()}
        p_pref = {k:e['is_preferred'] for k,e in pred_by_key.items()}
        overlap = g_pref.keys() & p_pref.keys()
        common += len(overlap)
        correct += sum(g_pref[t] == p_pref[t] for t in overlap)
        true_pref += sum(g_pref[t] for t in overlap)
        pred_pref += sum(p_pref[t] for t in overlap)
        good_pref += sum(g_pref[t] and p_pref[t] for t in overlap)
        has_fp = bool(p_pref.keys() - g_pref.keys())
        negatives += not g_pref
        with_fp += has_fp
        negatives_with_fp += has_fp and not g_pref
        tech = {k for k,e in gold_by_key.items() if e['type']=='HARD_SKILL' and e['text'].casefold() in
                {'c++','c#','.net','1с','r','go','sql'}}
        tech_total += len(tech)
        tech_good += len(tech & pred_by_key.keys())
    out['overall'] = aggregate(predictions, predictions)
    out['by_class'] = {kind:aggregate(predictions,predictions,kind=kind) for kind in KINDS}
    fs = [v['f1'] for v in out['by_class'].values() if v['support']]
    out['macro_f1'] = sum(fs)/len(fs)
    out['by_field'] = {field:aggregate(predictions,predictions,field=field) for field in ('requirements','duties')}
    out['preferred'] = dict(correct=correct,common=common,true_pref=true_pref,pred_pref=pred_pref,
                            good_pref=good_pref, all_gold_pref=sum(sum(e['is_preferred'] for e in rows[k]['gold'])
                                                                  for k in predictions))
    out['fp_docs'] = [with_fp,len(predictions)]
    out['fp_neg_docs'] = [negatives_with_fp,negatives]
    out['short_tech'] = [tech_good,tech_total]
    return out, predictions

def bootstrap(left, right, seed=42, draws=10000):
    keys = list(left)
    assert set(keys) == set(right)
    a = [match(rows[k]['gold'],left[k]) for k in keys]
    b = [match(rows[k]['gold'],right[k]) for k in keys]
    rng = random.Random(seed)
    values = [[] for _ in ('P','R','F1')]
    def scores(items, sampled):
        t,p,n = map(sum, zip(*(items[i] for i in sampled),strict=True))
        return ratio(t,t+p),ratio(t,t+n),ratio(2*t,2*t+p+n)
    for _ in range(draws):
        sampled = rng.choices(range(len(keys)),k=len(keys))
        for xs,u,v in zip(values,scores(a,sampled),scores(b,sampled),strict=True):
            if u is not None and v is not None:
                xs.append(v-u)
    return {name:[sorted(xs)[int(0.025*(len(xs)-1))],sorted(xs)[int(0.975*(len(xs)-1))]]
            for name,xs in zip(('precision','recall','f1'),values,strict=True)}

if __name__ == '__main__':
    import sys
    for group in sys.argv[1:]:
        collected = {}
        for path in sorted(p.glob(f'{group}-N*.json')):
            if path.stat().st_size:
                report_data, predictions = report(path)
                collected[report_data['mode']] = predictions
                print(json.dumps(report_data,ensure_ascii=False))
        if group == 'real' and 'N0' in collected:
            for mode in ('N1','N1-duties','N1-req'):
                if mode in collected:
                    print(mode, bootstrap(collected['N0'],collected[mode]))
```

</details>
