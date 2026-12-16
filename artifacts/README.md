# Подтверждения запуска

## MLflow

[Оба запуска](screens/runs.jpg) · [Метрики logreg](screens/logreg.jpg) · [Связь версии 1 с запуском](screens/registry.jpg) · [Идентификаторы и запрос](mlflow.json)

![MLflow, выбранный запуск](screens/logreg.jpg)

## Airflow и Docker

Снимок ниже показывает локальный [HTML-отчёт](report.html), собранный report.py из фактических ответов команд Airflow и журналов контейнера. Исходные данные доступны в [графе зависимостей](airflow.dot), [состояниях задач](airflow.json) и [трёх сериях проверки отката](rollback.json).

![Сводка по журналам](screens/airflow-rollback-report.jpg)

## API

[Схема Swagger](screens/swagger.jpg) · [Успешный запрос целиком](screens/predict-full.jpg) · [Ошибка возраста](screens/invalid.jpg) · [Все 20 HTTP-ответов](smoke.json)

![Запрос в контейнере](screens/predict.jpg)

## Итоговая проверка

[Запуск GitHub Actions](https://github.com/Summit67/bank-churn-ml-lifecycle/actions/runs/49805983022) · [Результат каждого шага](ci.json)

[Матрицы ошибок и метрики](test.json) рассчитаны на отложенных данных. Строки матрицы обозначают фактический класс, столбцы — прогноз. Порядок классов 0, 1.
