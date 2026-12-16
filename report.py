"""Generate an offline evidence page from captured Airflow and Docker outputs."""
from pathlib import Path
import json
from html import escape

root = Path("artifacts")


def load(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf8"))


def table(head, rows):
    header = "".join(f"<th>{escape(h)}</th>" for h in head)
    html = f"<table><thead><tr>{header}</tr></thead><tbody>"
    for row in rows:
        html += "<tr>"
        for value in row:
            style = {"success":"ok", "failed":"bad", "upstream_failed":"skip",
                     "Откат":"bad", "Работает":"ok"}.get(str(value), "")
            html += f'<td class="{style}">{escape(str(value))}</td>'
        html += "</tr>"
    return html + "</tbody></table>"


runs, demo, smoke = load("airflow"), load("rollback"), load("smoke")
steps = ["prepare", "evaluate", "validate", "publish"]
rows = []
for name in ("candidate_v1", "blocked_v1", "repeat_v1"):
    states = {s["task_id"]:s["state"] for s in runs[name]}
    rows.append([name, *(states[s] for s in steps)])
html = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BankChurn · Отчёт о проверке</title>
<style>
body{background:#f3f6fa;color:#182e49;font:16px/1.5 'Segoe UI',sans-serif;margin:3% auto;padding:0 4%;max-width:1080px}
h1{font-size:32px;margin:0}h2{margin:28px 0 10px;font-size:21px}
p{color:#475b72;margin:8px 0}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:10px 14px;border-bottom:1px solid #dae3ed}th{color:white;background:#183653}
.ok{color:#096451;background:#e4f7ef}.bad{color:#ab321e;background:#ffe9df}.skip{color:#634717;background:#fff3ce}
small{font-weight:bold;color:#086951;letter-spacing:1px}a{color:#17578e}
</style><main><small>BANKCHURN / V1 · ОТЧЁТ ПО ЖУРНАЛАМ</small>
<h1>Проверка модели и откат сервиса</h1>
<h2>Airflow · bank_churn_quality</h2>"""
html += table(["Запуск", *steps], rows)
html += """<p>Базовая модель получила F1 = 0. Проверка остановила выпуск. Повторный запуск логистической регрессии завершился успешно.</p>
<h2>Docker · три серии по 20 корректных запросов</h2>"""
html += table(["Версия", "Лимит, байт", "Ошибки", "p95, мс", "Решение"],
              [[r["release"], r["max_bytes"], f'{r["error_rate"]:.0%}', r["p95_ms"],
                "Откат" if r["rollback"] else "Работает"] for r in demo])
events = smoke["events"]
html += f"""<p>В демонстрации v2-demo лимит снизили до 64 байт. После возврата к 4096 байтам повторная проверка прошла успешно.</p>
<h2>FastAPI · проверка всех {len(events)} запросов</h2>
<p>HTTP 200 получили {sum(e['status']==200 for e in events)} корректных примеров.
HTTP 422 получили {sum(e['status']==422 for e in events)} ошибочных примера.</p>
<p>Источники · <a href="airflow.json">Airflow CLI</a> · <a href="rollback.json">Журналы Docker</a> ·
<a href="smoke.json">Ответы API</a></p></main></html>"""
(root / "report.html").write_text(html, encoding="utf8")
