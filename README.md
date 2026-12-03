# Переобучение по drift и A/B тест модели

Пайплайн построен на датасете Bank Marketing (UCI). Это 41 188 звонков португальского банка с мая 2008 по ноябрь 2010, цель `y` показывает, оформил ли клиент депозит.

Как всё работает:

1. Airflow раз в сутки сравнивает новый батч с данными, на которых обучена текущая Production-модель.
2. Если PSI больше 0.2, запускается PyCaret AutoML.
3. Новая модель регистрируется в MLflow Model Registry. В Staging она попадает, если на holdout не хуже Production.
4. Flask-роутер делит трафик между Production (A) и Staging (B) и пишет каждый запрос в лог.
5. `src/analyze_ab.py` по этому логу решает, переводить ли B в Production.

| Файл | Назначение |
|---|---|
| [dags/retrain_on_drift.py](dags/retrain_on_drift.py) | DAG: ожидание батча, drift, AutoML, регистрация, Staging |
| [src/drift.py](src/drift.py) | PSI и KS-тест по признакам, отчёт в `logs/drift/` |
| [src/train.py](src/train.py) | PyCaret `setup → compare_models → save_model`, лог в MLflow |
| [src/registry.py](src/registry.py) | регистрация версии, проверка перед Staging, promote и reject |
| [app.py](app.py) | Flask-роутер A/B |
| [src/analyze_ab.py](src/analyze_ab.py) | метрики A и B, тесты значимости, решение |
| [scripts/](scripts) | загрузка данных, нарезка батчей, первая модель, симуляция трафика |
| [reports/](reports) | отчёт A/B, графики, leaderboard PyCaret |
| [logs/](logs) | лог запросов роутера, фидбек, отчёты drift |

Все параметры задаются в `.env`, шаблон лежит в [.env.example](.env.example). Там пороги PSI и AUC, доля трафика на B, стоимость звонка и доход с депозита.

## Запуск

Нужен Docker. Образ занимает 2.8 ГБ, первая сборка идёт около 12 минут.

```bash
cp .env.example .env
docker compose build
docker compose up -d postgres airflow-init airflow-webserver airflow-scheduler mlflow
docker compose run --rm ml python scripts/download_data.py
docker compose run --rm ml python scripts/make_batches.py
docker compose run --rm ml python scripts/bootstrap_production.py
```

Airflow открывается на http://localhost:8080, логин и пароль берутся из `.env`. MLflow открывается на http://localhost:5050: порт 5000 на macOS занят AirPlay Receiver.

Прогон DAG без дрейфа (по расписанию, после снятия с паузы) и с дрейфом (ручной запуск):

```bash
cp data/batches/batch_no_drift.csv data/incoming/
docker compose exec airflow-scheduler airflow dags unpause retrain_on_drift
cp data/batches/batch_drift.csv data/incoming/
docker compose exec airflow-scheduler airflow dags trigger retrain_on_drift
```

Второй файл нужно класть после того, как первый прогон закончится. Сенсор берёт из `data/incoming/` первый файл по алфавиту.

A/B тест:

```bash
docker compose up -d app
docker compose run --rm ml python scripts/simulate_traffic.py data/batches/ab_period.csv
docker compose run --rm ml python -m src.analyze_ab --apply
```

Перед отправкой трафика `simulate_traffic.py` переносит лог предыдущего теста в `logs/archive/`, и анализ видит только новый тест.

Все сервисы собраны из одного образа ([docker/Dockerfile](docker/Dockerfile)). Поэтому модель, сохранённую в задаче Airflow, Flask распаковывает теми же версиями pycaret и scikit-learn.

MLflow закреплён на версии 2.17.2. С версии 2.18 стек активных run'ов в MLflow стал thread-local, и `setup(log_experiment=True)` в PyCaret 3.3.2 падает с `AttributeError: 'ThreadLocalVariable' object has no attribute 'copy'`.

## Данные

Файл UCI отсортирован по дате звонка, поэтому [scripts/make_batches.py](scripts/make_batches.py) режет его по номеру строки. Признак `duration` удалён: длительность разговора известна только после звонка.

| Батч | Строки файла | Период | Строк | Доля y=1 | Зачем |
|---|---|---|---|---|---|
| reference | 0–23 999, кроме batch_no_drift | май–октябрь 2008 | 19 200 | 0.045 | обучение v1 |
| batch_no_drift | случайные 20% строк 0–23 999 | май–октябрь 2008 | 4 800 | 0.051 | прогон DAG без дрейфа |
| batch_drift | 24 000–35 999 | октябрь 2008 – май 2009 | 12 000 | 0.107 | прогон DAG с дрейфом, обучение v2 |
| ab_period | 36 000–41 187 | май 2009 – ноябрь 2010 | 5 188 | 0.434 | трафик A/B теста |

## Drift

PSI для непрерывных признаков считается по 10 квантильным бинам reference. Категориальные признаки и признаки с 10 или меньше значениями сравниваются по частотам значений. Доля пустого бина ограничена снизу 1e-4. Дрейф объявляется, если max PSI по признакам больше `PSI_THRESHOLD=0.2`.

Признаки `month` и `day_of_week` из проверки исключены: у любого нового периода другие месяцы. KS-тест считается для справки. На тысячах строк он отвергает равенство распределений и при малом сдвиге: у `age` в batch_drift PSI равен 0.026, а p-value KS равен 6.5e-38.

| Батч | max PSI | Признак | Решение | Отчёт |
|---|---|---|---|---|
| batch_no_drift | 0.0038 | job | дрейфа нет | [drift_20261203_030725_972422.json](logs/drift/drift_20261203_030725_972422.json) |
| batch_drift | 17.03 | emp_var_rate | дрейф | [drift_20261203_030741_353016.json](logs/drift/drift_20261203_030741_353016.json) |

В batch_drift PSI выше 0.2 у восьми признаков:

- макропоказатели: emp_var_rate 17.03, nr_employed 17.03, cons_price_idx 15.88, cons_conf_idx 15.88, euribor3m 8.12;
- история прошлых контактов: previous 2.16, poutcome 2.14;
- канал звонка: contact 1.19.

## DAG

```
wait_for_batch → take_batch → check_drift → branch_on_drift ─┬─ no_drift
                                                             └─ train_automl → register_model → validate_and_stage
```

- `wait_for_batch` — это FileSensor на `data/incoming/*.csv` с `mode="reschedule"` и `soft_fail=True`. Если файла нет час, прогон помечается skipped.
- `take_batch` сразу переносит файл в `data/processed/`. Так следующий прогон его не возьмёт, а тег `train_data` новой модели указывает на постоянный путь.
- `check_drift` сравнивает батч с файлом из тега `train_data` текущей Production-версии.
- Расписание `@daily`, `catchup=False`.
- pycaret и mlflow импортируются внутри задач, чтобы не замедлять парсинг DAG в scheduler.

| Прогон | Батч | Ветка | train_automl, register_model, validate_and_stage |
|---|---|---|---|
| scheduled__2026-12-02 | batch_no_drift | no_drift | skipped |
| manual__drift_batch | batch_drift | train_automl | success |

## AutoML

[src/train.py](src/train.py) отрезает последние 20% строк батча как holdout и передаёт их в `setup` через `test_data`. Затем идут `compare_models(sort="AUC")` и `save_model`. `finalize_model` не вызывается: он дообучил бы модель на holdout.

PyCaret логирует каждую модель из `compare_models` отдельным run в эксперименте `bank_marketing_retrain`. Кроме того, `train.py` пишет run `best_<id>`: параметры лучшей модели, метрики `cv_*` и `holdout_*`, leaderboard и саму модель с сигнатурой входа.

В `setup` включён `fold_shuffle=True`. Без него StratifiedKFold режет отсортированный по дате файл на сплошные куски месяцев. На reference AUC на CV у всех 13 моделей тогда получался от 0.28 до 0.49.

Топ-3 по AUC на кросс-валидации, полные таблицы лежат в [reports/leaderboard_v1_reference.csv](reports/leaderboard_v1_reference.csv) и [reports/leaderboard_v2_batch_drift.csv](reports/leaderboard_v2_batch_drift.csv):

| Обучение | 1 | 2 | 3 |
|---|---|---|---|
| v1, reference | AdaBoost 0.606 | Logistic Regression 0.599 | Ridge 0.599 |
| v2, batch_drift | Gradient Boosting 0.768 | AdaBoost 0.768 | LightGBM 0.761 |

На reference recall всех моделей при пороге 0.5 равен 0. В 2008 году шла первая кампания, у клиентов ещё нет истории контактов (`poutcome`, `previous`), и сигнала мало.

## Registry

| Версия | Модель | Путь по стадиям | AUC на holdout своего батча |
|---|---|---|---|
| v1 | AdaBoost | None → Production (`bootstrap_production.py`) | 0.422 |
| v2 | Gradient Boosting | None → Staging (DAG) → Archived (A/B) | 0.575 |

`stage_if_better` считает метрики новой версии и Production на holdout нового батча (май 2009). Версия идёт в Staging, если её AUC не ниже, чем у Production, и не ниже `MIN_AUC=0.55`. У v2 получилось 0.575, у v1 на том же holdout 0.511.

У v2 AUC на перемешанных фолдах 0.768, а на holdout 0.575. Holdout лежит по времени после обучающих строк, а на CV модель видит соседние дни того же периода. Порог 0.55 отсекает модели уровня случайного угадывания (0.5).

Значение 0.55 выбрано после первого прогона DAG. Исходный порог 0.7 не пропустил бы v2 в Staging, хотя на том же holdout она лучше Production: 0.575 против 0.511.

В теги версии пишутся:

- источник данных: `train_data`, `holdout_data`;
- причина переобучения: `drift_max_psi`, `drift_feature`;
- результаты проверки: `gate_*`.

В описание версии копируются метрики run. Метрики `holdout_*` из PyCaret посчитаны при пороге 0.5, `gate_*` при рабочем пороге 0.1.

## Роутер

[app.py](app.py) при старте загружает `models:/bank_marketing_clf/Production` как A и `.../Staging` как B. Номер бакета пользователя равен `md5(user_id) % 100`. Если бакет меньше `b_share * 100`, запрос уходит в B. Встроенный `hash()` для строк не подходит: он солится заново в каждом процессе.

| Endpoint | Что делает |
|---|---|
| `POST /predict` | `{"user_id", "features"}`, возвращает вариант, версию, вероятность, предсказание |
| `POST /feedback` | `{"request_id", "actual"}`, фактический исход |
| `GET/POST /config` | читает и меняет `b_share` без рестарта |
| `POST /reload` | перечитывает модели из Registry |
| `GET /health` | версии моделей, `b_share`, порог |

Каждый запрос пишется в [logs/predictions.csv](logs/predictions.csv): время, request_id, user_id, бакет, вариант, версия модели, run_id, b_share, признаки в JSON, вероятность, предсказание, задержка. Медиана задержки 17 мс у A и 16 мс у B. Фидбек пишется в [logs/feedback.csv](logs/feedback.csv).

Gunicorn запущен с одним воркером и четырьмя потоками. Доля трафика и модели хранятся в памяти процесса, и с несколькими воркерами `/config` и `/reload` меняли бы их только в одном воркере.

Порог классификации равен `COST_PER_CALL / REVENUE_PER_DEPOSIT = 5 / 50 = 0.1`: звонок окупается, когда p · 50 > 5.

## A/B тест

[scripts/simulate_traffic.py](scripts/simulate_traffic.py) отправляет 5 188 строк ab_period в роутер, на каждый ответ сразу отправляет фидбек с настоящим `y`. Строки перемешаны с seed 42, иначе фаза 50/50 пришлась бы на 2010 год, где доля подписок выше. Первая половина запросов шла при `b_share=0.3`, вторая при `b_share=0.5`.

| b_share | Запросов | Ушло в B | Доля B | 95% CI | p (биномиальный тест) |
|---|---|---|---|---|---|
| 0.3 | 2 594 | 787 | 0.303 | 0.286–0.321 | 0.72 |
| 0.5 | 2 594 | 1 312 | 0.506 | 0.487–0.525 | 0.57 |

Полный отчёт лежит в [reports/ab_report.md](reports/ab_report.md), там же [матрицы ошибок](reports/img/ab_confusion.png) и [ROC-кривые](reports/img/ab_roc.png).

| Метрика | A (v1), n=3 089 | B (v2), n=2 099 | B − A | Проверка |
|---|---|---|---|---|
| ROC-AUC | 0.473 | 0.649 | +0.175 | bootstrap 95% CI [+0.142, +0.209] |
| Accuracy | 0.431 | 0.607 | +0.176 | chi-square, p = 1.3e-35 |
| Recall | 1.000 | 0.593 | −0.407 | chi-square, p = 1.2e-142 |
| Conversion rate (TP / звонки) | 0.431 | 0.548 | +0.117 | chi-square, p = 1.6e-10 |
| Доля клиентов, которым звоним | 1.000 | 0.474 | −0.526 | |
| Прибыль на 1000 запросов | 16 544 | 10 612 | −5 932 | t-тест Уэлча, p = 7.9e-21 |

Правило записано в коде до запуска теста: B идёт в Production, если прибыль на запрос у неё значимо выше и recall значимо не ниже. Recall у B значимо ниже, прибыль тоже ниже, поэтому v2 переведена в Archived, Production остаётся v1.

B ранжирует клиентов лучше: AUC 0.649 против 0.473, у A этот показатель на уровне случайного угадывания. Но вероятности v1 на ab_period лежат в диапазоне 0.31–0.50, все выше порога 0.1, и A советует звонить всем: в матрице ошибок A нет ни одного TN и FN. При доле подписок 43% и цене звонка в 10% от дохода с депозита звонить всем выгоднее.

v2 обучена на периоде с долей подписок 10.7%. Её вероятности занижены для 2009–2010 годов, и она отсекает 52.6% клиентов, среди которых много тех, кому звонить выгодно.

При 3 089 и 2 099 запросах в группах тест с alpha 0.05 и мощностью 0.8 находит разницу accuracy от 4.0 п.п. и разницу recall от 4.5 п.п. Наблюдаемые разницы, +17.6 и −40.7 п.п., в несколько раз больше.

User engagement из списка бизнес-метрик задания не считается. В данных одна строка на звонок, сессий и повторных обращений клиента нет.

## Чек-лист

| Пункт задания | Где выполнен |
|---|---|
| Сенсор отслеживает drift, retraining только при drift > threshold | FileSensor `wait_for_batch` ждёт батч, `check_drift` считает PSI, `branch_on_drift` пускает обучение только при max PSI > 0.2; прогоны в разделе DAG |
| PyCaret без ручных шагов: setup → compare_models → save_model | [src/train.py](src/train.py), вызывается задачей `train_automl` |
| Эксперименты и параметры в MLflow | эксперимент `bank_marketing_retrain`: run на каждую модель из compare_models с параметрами и 8 метриками, run `best_*` с leaderboard и моделью |
| Модель в Registry с метриками и стадиями | [src/registry.py](src/registry.py), таблица в разделе Registry |
| Роутер делит трафик и логирует версию модели | [app.py](app.py), [logs/predictions.csv](logs/predictions.csv), проверка доли в разделе A/B тест |
| Метрики в едином отчёте, accuracy и recall | [reports/ab_report.md](reports/ab_report.md) |
| Версионирование, конфиг через .env | история git, [.env.example](.env.example) |

## Ограничения

- Метки приходят сразу после предсказания. В реальности исход по депозиту известен через недели, и тест длился бы дольше.
- Каждый user_id (`client_<номер строки>`) встречается в трафике один раз. То, что пользователь при повторном запросе остаётся в своей группе, следует из детерминированного md5, но в симуляции не проверялось.
- Цены звонка и депозита (5 и 50) условные. От них зависят порог классификации и решение по прибыли.
- Доля трафика `b_share` после рестарта роутера возвращается к значению `B_SHARE` из `.env`.
