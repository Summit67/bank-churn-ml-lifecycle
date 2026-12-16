# Прогнозирование оттока клиентов банка

Учебный проект по жизненному циклу ML-моделей, вариант В. Аналитик отдела удержания получает бинарный прогноз по десяти признакам клиента. Значение `1` означает риск ухода, `0` — прогноз сохранения клиента. Горизонт прогноза неизвестен, поскольку в таблице нет дат ухода.

**На отложенной выборке из 1 500 клиентов модель нашла 238 из 305 уходов.** Ещё 259 клиентов получили ложное предупреждение. До практического применения нужно оценить стоимость таких контактов и проверить качество на более свежих данных.

[Паспорт проекта](project_passport.md) · [Скриншоты и журналы](artifacts/README.md) · [Набор v1 и разбор ошибок](eval/README.md) · [GitHub Actions](https://github.com/Summit67/bank-churn-ml-lifecycle/actions)

## Как устроен проект

```mermaid
flowchart LR
  A[Данные Kaggle] --> B[Обучение и сравнение]
  B --> C[MLflow Registry]
  C --> D[Экспорт коэффициентов]
  D --> E[Airflow или CLI]
  E --> F{Пороги F1}
  F -->|Пройдены| G[Публикация кандидата]
  F -->|Нарушены| H[Блокировка]
  G --> I[FastAPI в Docker]
  I --> J[Журналы и откат]
```

Этапы запускаются отдельно. Airflow публикует локальный файл кандидата. При сборке образа выполняется тот же конвейер по тем же входным файлам. Замена работающего контейнера выполняется явно.

## Быстрый запуск после клонирования

Команды ниже приведены для PowerShell. Нужны Git, Python 3.12 или 3.13 и Docker Desktop с Linux-контейнерами. В примерах используется Python 3.13 из Anaconda. Можно заменить путь к нему на свой. Для первого скачивания пакетов и образов нужен интернет. GPU и платные API не используются. Для Airflow желательно выделить Docker 4 ГБ памяти. MLflow и Airflow можно запускать по очереди.

```powershell
git clone https://github.com/Summit67/bank-churn-ml-lifecycle.git
Set-Location bank-churn-ml-lifecycle
& "$HOME\anaconda3\python.exe" -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pipeline.run all logreg
& $py -m pytest -q
docker compose up -d --build api
& $py smoke.py
```

В новой сессии PowerShell снова задай `$py`. Для этих команд достаточно файлов репозитория. При запуске без Docker вместо команды Compose используй `& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --no-access-log`. Проверку запусти во втором терминале.

### Запрос к сервису

[Swagger UI](http://127.0.0.1:8010/docs) содержит схему всех полей. Настройки Compose описаны в [.env.example](.env.example). Файл .env не попадает в Git.

```powershell
$base = "http://127.0.0.1:8010"
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/version"
$case = Get-Content eval/cases_v1.jsonl -First 1 | ConvertFrom-Json
Invoke-RestMethod "$base/predict" -Method Post -ContentType "application/json" -Body ($case.input | ConvertTo-Json)
docker compose logs --tail 10 api
```

Для v1-01 ожидается `prediction=0`. Ответ включает `release`, `model_version`, `run_id` и уникальный `request_id`. Пустой запрос, неизвестное поле, отрицательный возраст или пропущенный баланс дают HTTP 422. Тело свыше 4096 байт даёт HTTP 413. Пример [полного ответа](artifacts/smoke.json).

## Обучение с исходными данными

Данные [Churn Modelling, Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) содержат 10 000 строк. Архив не публикуется. Подготовка сверяет SHA-256 и убирает фамилию, идентификатор и номер строки. Если загрузка вернула HTML, скачай архив со страницы источника и сохрани как churn-source.zip без перепаковки.

```powershell
Invoke-WebRequest https://www.kaggle.com/api/v1/datasets/download/shrutimechlearn/churn-modelling -OutFile churn-source.zip
& $py -m pip install -r requirements-mlflow.txt protobuf==6.33.6
& $py prepare_data.py
& $py evaluate.py
& $py log_mlflow.py
& $py export_models.py
& $py -m pipeline.run all logreg
& $py holdout.py
```

В VS Code выбери ядро этого окружения для [01_eda.ipynb](01_eda.ipynb) и [02_models.ipynb](02_models.ipynb). Стратификация с seed 42 даёт 7 000 строк для обучения, 1 500 для выбора и 1 500 для финального теста. Преобразования обучаются только на train. Число продуктов кодируется как категория, поскольку отток меняется немонотонно.

| Метод | F1 валидации | F1 на 18 случаях | F1 теста |
|---|---:|---:|---:|
| Самый частый класс | 0 | 0 | 0 |
| Логистическая регрессия | 0,5807 | 0,8421 | 0,5935 |

В 18 примерах доля уходов 50%. Они выбраны из валидации. Для итоговой оценки используется независимый тест. [Результаты и матрицы ошибок](artifacts/test.json).

### Эксперименты и выпуск

```powershell
& $py -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Открой [MLflow](http://127.0.0.1:5000), выбери Model training → Experiments → bank-churn. Сравни baseline и logreg. Для logreg доступны predictions.json, source_hashes.json, код и пример request.json. В Models → BankChurn открой ссылку на исходный запуск. Сервер запускай из корня проекта. При пустом списке проверь расположение mlflow.db и mlruns.

Каждый запуск log_mlflow.py создаёт два запуска и при успехе новую версию. export_models.py читает выбранную модель из Registry, экспортирует веса, масштабирование и категории в JSON и проверяет совпадение всех 1 500 меток валидации. Для baseline используется заново обученный константный классификатор. Повторная генерация обновляет локальные файлы моделей и отчётов. Чтобы развернуть новые веса, пересобери контейнер. Сохранённые в репозитории отчёты относятся к выпуску v1.

## Airflow

```powershell
docker compose up -d airflow
docker compose exec -T airflow airflow dags list
docker compose exec -T airflow airflow dags trigger bank_churn_quality -r candidate_v1
docker compose exec -T airflow airflow dags trigger bank_churn_quality -r blocked_v1 -c '{"model":"baseline"}'
docker compose exec -T airflow airflow dags trigger bank_churn_quality -r repeat_v1
docker compose exec -T airflow airflow dags list-runs -d bank_churn_quality
docker compose exec -T airflow airflow tasks states-for-dag-run bank_churn_quality blocked_v1
```

Команды с JSON рассчитаны на PowerShell 7.3+. Дождись появления DAG в списке. Если планировщик ещё не подхватил файл, выполни `docker compose exec -T airflow airflow dags reserialize`. При повторе выбирай новые идентификаторы запусков. Для [веб-интерфейса](http://127.0.0.1:8080) в режиме standalone имя пользователя admin, случайный пароль находится внутри контейнера в /opt/airflow/standalone_admin_password.txt. Не публикуй его. Для остановки используй `docker compose stop airflow`.

| Шаг | Вход | Сохранённый результат |
|---|---|---|
| prepare | JSON модели, правила, контрольные строки | prepare.json с проверенными входами |
| evaluate | 18 строк и обезличенные пары меток валидации | evaluate.json с F1 и ошибками |
| validate | Метрики и gate_v1.json | validate.json с решением |
| publish | Положительное решение и версия | publish.json с коэффициентами |

Папка runtime зависит от хеша модели, набора и правил. Повтор с теми же входами атомарно заменяет файлы одинаковым содержимым. В CI и Airflow модель заново предсказывает 18 примеров, а F1 валидации пересчитывается по сохранённым меткам. Для полного пересчёта с сырыми данными используй evaluate.py. Команда `python -m pipeline.run all baseline` завершается с ошибкой по замыслу. В этом случае publish не выполняется.

## CI, мониторинг и восстановление

До подтверждения права workflow файл находится в [ci/ci.yml](ci/ci.yml). Для активации его нужно разместить в .github/workflows/ci.yml. После активации workflow запускается на push, pull request или вручную через Actions → Bank churn → Run workflow. Он проверяет пороги, тесты API, сборку и 20 запросов к контейнеру. Ввод клиента и его персональные идентификаторы не записываются в журналы. Хранятся версия, время, маршрут, статус, размер, длительность и request_id.

```powershell
& $py demo.py
& $py report.py
```

Для demo.py нужен собранный образ bank-churn:v1 и свободный порт 8011. На отдельном контейнере проверяются 20 корректных запросов в каждой серии. Если доля ошибок превышает 10% либо p95 превышает 250 мс, демонстрация возвращает конфигурацию v1 и повторяет smoke-test. В плохой версии меняется только лимит запроса. [Подробная сводка](artifacts/rollback.json).

Для ручного отката на сохранённый образ из PowerShell выполни

```powershell
$env:RELEASE="v1"
$env:MAX_BYTES="4096"
$env:MODEL_NAME="logreg"
docker compose up -d --no-build --force-recreate api
& $py smoke.py
```

Если порт занят, проверь `docker compose ps` и `docker compose logs --tail 30 api`. При отсутствии publish.json повтори конвейер и проверь оба порога. Остановка проекта выполняется командой `docker compose --profile airflow down`. Том с историей Airflow сохраняется.

Чтобы отслеживать качество после запуска, в отдельной защищённой таблице связывают request_id, прогноз и подтверждённый позднее уход. На окне из 500 размеченных прогнозов с обоими классами F1 ниже 0,55 служит сигналом для проверки состава клиентов, разметки и версии. Если падение подтверждается после обновления, возвращают проверенную конфигурацию. В учебном сервисе поток новых меток отсутствует, продемонстрирован сбой приёма запросов. Возраст и пол используются только для учебного анализа. Перед реальным применением требуется отдельная проверка ошибок по группам и допустимости использования признаков.
