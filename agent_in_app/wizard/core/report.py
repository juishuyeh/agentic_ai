"""業務規則：把資料依設定排成報表文字。純函式，不碰介面、不碰檔案。"""
import csv
import io
import json

HEADERS = ("區域", "營收", "成長率")
SAMPLE_ROWS = (                      # 內建的示範資料
    ("北區", 1234567.891, 0.12345),
    ("中區", 845210.5, -0.03216),
    ("南區", 990001.256, 0.08872),
    ("東區", 310450.0, 0.15009),
)
FORMATS = ("csv", "markdown", "json")
EXT = {"csv": "csv", "markdown": "md", "json": "json"}
DECIMALS = (0, 1, 2, 3, 4)
BAD_TITLE_CHARS = set('\\/:*?"<>|')


def _num(v: float, d: int) -> str:
    return f"{v:.{d}f}"


def render(settings: dict, rows=SAMPLE_ROWS) -> str:
    fmt, d, title = settings["format"], settings["decimals"], settings["title"]
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(HEADERS)
        w.writerows((r, _num(v, d), _num(g, d)) for r, v, g in rows)
        return buf.getvalue()
    if fmt == "markdown":
        lines = [f"# {title}", "", "| " + " | ".join(HEADERS) + " |", "|---|---:|---:|"]
        lines += [f"| {r} | {_num(v, d)} | {_num(g, d)} |" for r, v, g in rows]
        if settings["summary"]:
            lines.append(f"| **合計** | **{_num(sum(v for _, v, _ in rows), d)}** | |")
        return "\n".join(lines) + "\n"
    if fmt == "json":
        data = {"title": title,
                "rows": [dict(zip(HEADERS, (r, round(v, d), round(g, d)))) for r, v, g in rows]}
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    raise ValueError(f"unknown format {fmt!r}")


def file_name(settings: dict) -> str:
    return f"{settings['title']}.{EXT[settings['format']]}"
