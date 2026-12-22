"""Статический HTML-отчёт по анимациям Rise of Rome: только stdlib, UTF-8, без JS."""
import html

_PRIORITY = {"error": 0, "rejected": 1, "blocked": 2, "below": 3,
             "retry": 4, "running": 5, "queued": 6, "accepted": 7,
             "auxiliary": 8}
_STATUS_RU = {"queued": "в очереди", "running": "выполняется", "accepted": "принято",
              "retry": "повтор", "blocked": "блокировано", "below": "ниже порога",
              "error": "ошибка", "rejected": "отклонено",
              "auxiliary": "вспомогательный слой"}
_CSS = ("body{background:#121417;color:#d7dde4;font:14px/1.45 system-ui,sans-serif;"
        "margin:18px}h1{font-size:19px}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #2a3038;padding:4px 8px;text-align:left}"
        "th{background:#1a1f26}tr:nth-child(even){background:#171b20}"
        "a{color:#7fb4e8}")


def _pct(value):
    """Значение 0-1 → строка процента с 4 знаками после запятой."""
    if value is None:
        return "—"
    return "{:.4f}%".format(100.0 * float(value))


def _is_safe(path):
    """Относительный путь без .., схемы, обратного слэша и ведущих слэшей."""
    text = str(path)
    return (bool(text) and ".." not in text and "\\" not in text
            and ":" not in text and not text.startswith("/") and "//" not in text)


def _cell(path):
    """Ссылка только на безопасный относительный путь (без .., схемы, обратного слэша)."""
    if not _is_safe(path):
        return html.escape(str(path))
    text = str(path)
    return '<a href="{}">{}</a>'.format(html.escape(text, quote=True), html.escape(text))


def report(rows):
    """Полный HTML-отчёт: все строки, предварительная сортировка по приоритету проблем."""
    ordered = sorted(rows, key=lambda r: _PRIORITY.get(str(r.get("status", "error")), 9))
    counts = {}
    for row in ordered:
        status = str(row.get("status", "неизвестно"))
        counts[status] = counts.get(status, 0) + 1
    anim = [r for r in ordered if str(r.get("status", "неизвестно")) != "auxiliary"]
    all_accepted = bool(anim) and all(r.get("status") == "accepted" for r in anim)
    names = {row.get("name") for row in anim}
    summary = ("Все анимации приняты." if all_accepted
               else "Не все анимации приняты, статусы ниже.")
    out = ['<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">',
           "<title>Анимации Rise of Rome</title><style>{}</style></head><body>".format(_CSS),
           "<h1>Анимации Rise of Rome</h1>",
           "<p>{}</p><p>Анимаций {}, уникальных имён {}.</p><ul>".format(
               summary, len(anim), len(names))]
    for status in sorted(counts, key=lambda s: _PRIORITY.get(s, 9)):
        out.append("<li>{} — {}</li>".format(
            html.escape(_STATUS_RU.get(status, status)), counts[status]))
    out.append("</ul><p>mean IoU усреднён по 32 видам и всем фазам клипа, "
               "порог приёмки — 95% по каждой анимации и проверка GLB. "
               "Метрика описывает силуэт, а не точность материала.</p>")
    out.append("<table><tr><th>Клип</th><th>Действие</th><th>Файл</th><th>Статус</th>"
               "<th>mean</th><th>minimum</th><th>Худший вид/фаза</th><th>Видов ниже</th>"
               "<th>Попытки</th><th>Причина</th><th>Модель</th></tr>")
    for row in ordered:
        status = str(row.get("status", "неизвестно"))
        worst = row.get("worst")
        if isinstance(worst, (list, tuple)) and len(worst) == 2:
            worst_txt = "вид {}, фаза {}".format(int(worst[0]) + 1, int(worst[1]) + 1)
        else:
            worst_txt = "—"
        vals = [row.get("name", "—"), row.get("action", "—"), row.get("file", "—"),
                _STATUS_RU.get(status, status), _pct(row.get("mean")),
                _pct(row.get("minimum")), worst_txt, row.get("below_views", "—"),
                row.get("attempts", "—"), row.get("note", "—")]
        tds = "".join("<td>{}</td>".format(html.escape(str(v))) for v in vals)
        path = row.get("path", "")
        model_cell = _cell(path)
        if path and _is_safe(path):
            folder = str(path).rpartition("/")[0]
            model_cell += " " + _cell(folder + "/worst.png" if folder else "worst.png")
        out.append("<tr>" + tds + "<td>" + model_cell + "</td></tr>")
    out.append("</table></body></html>")
    return "\n".join(out)
