import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from math import isclose

topics = {"penicillins": "Пенициллины", "spices": "Пряности", "foaming_agents": "Пенообразователи"}

def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def num(row, key):
    value = row.get(key)
    return int(float(value)) if value else None

def clean_record_value(item, key):
    val = item.get(key) if isinstance(item, dict) else None
    return val.strip() if isinstance(val, str) else ""

def parse_raw(record):
    content = (record.get("content") or "").strip()
    if record.get("finish_reason") == "length":
        return "Лимит токенов", None
    if not content:
        return "Пустой ответ", None
    ticks = chr(96) * 3
    fenced = re.fullmatch(ticks + r"(?:json)?\s*(.*?)\s*" + ticks, content, re.IGNORECASE | re.DOTALL)
    try:
        payload = json.loads(fenced.group(1) if fenced else content)
    except ValueError:
        return "Некорректный JSON", None
    values = payload.get("molecules") if isinstance(payload, dict) else None
    if not isinstance(values, list):
        return "Нет массива molecules", None
    return ("30 записей" if len(values) == 30 else "Другое число записей"), values

def failure(error):
    for needle, label in [
        ("HTTP 402", "HTTP 402"), ("HTTP 404", "HTTP 404"),
        ("APITimeoutError", "Тайм-аут"), ("лимиту токенов", "Лимит токенов"),
        ("ожидалось 30", "Число записей"),
    ]:
        if needle in error:
            return label
    return "Формат ответа"

def collect_results(root):
    result = {"runs": [], "pairs": [], "molecules": [], "raw": [], "success": []}
    for folder in sorted(d for d in root.iterdir() if d.is_dir()):
        stamp = folder.name
        time_utc = datetime.strptime(stamp, "%Y%m%dT%H%M%S%fZ").strftime("%H:%M:%S")
        assessed = defaultdict(list)
        for row in read_csv(folder / "molecules.csv"):
            key = (row["vendor"], row["topic"], row["model"])
            assessed[key].append(row)
            result["molecules"].append([
                stamp, *key, row["returned_model"], num(row, "slot"), row["name"], row["smiles"],
                row["declared_formula"], row["rdkit_formula"], row["canonical_smiles"], row["topic_evidence"],
                row["name_status"], row["topic_status"], row["flags"], num(row, "attempts"),
            ])

        raw_by_key = defaultdict(list)
        for f in sorted(folder.glob("*.json")):
            record = json.loads(f.read_text(encoding="utf-8"))
            key = (record["vendor"], record["topic"], record["model"])
            diagnosis, records = parse_raw(record)
            raw_by_key[key].append((record, records))
            result["raw"].append([
                stamp, *key, record.get("attempts") or 1, record.get("returned_model"),
                record.get("finish_reason"), len(record.get("content") or ""), diagnosis,
                len(records) if records is not None else None, f.name,
            ])

        seen = set()
        for row in read_csv(folder / "metrics.csv"):
            key = (row["vendor"], row["topic"], row["model"])
            assert key not in seen
            seen.add(key)
            ok = row["status"] == "ok"
            details = assessed.pop(key, [])
            if ok:
                valid = [item["canonical_smiles"] for item in details if item["canonical_smiles"]]
                counts = Counter(item["name_status"] for item in details)
                checked = ["exact_match", "same_connectivity", "name_structure_mismatch"]
                for field, measured in {
                    "returned": len(details), "valid": len(valid), "unique_valid": len(set(valid)),
                    "flagged": sum(bool(item["flags"]) for item in details),
                    "name_exact": counts[checked[0]], "name_same_connectivity": counts[checked[1]],
                    "name_mismatch": counts[checked[2]],
                    "name_unverified": len(details) - sum(counts[status] for status in checked),
                }.items():
                    assert num(row, field) == measured, (stamp, key, field, measured, row[field])
                assert sorted(num(item, "slot") for item in details) == list(range(1, 31))
                assert isclose(float(row["validity"]), len(valid) / len(details))
                assert isclose(float(row["uniqueness"]), len(set(valid)) / len(valid))
                assert isclose(float(row["unique_valid_yield"]), len(set(valid)) / len(details))
                raw, entries = max(raw_by_key[key], key=lambda item: item[0].get("attempts") or 1)
                assert raw.get("finish_reason") == "stop" and len(entries) == 30
                for source, item in zip(entries, sorted(details, key=lambda x: num(x, "slot"))):
                    for name, csv_field in (("name","name"),("smiles","smiles"),("formula","declared_formula")):
                        assert clean_record_value(source, name) == item[csv_field], (stamp, key, name)
                result["success"].append({
                    "pair_row": len(result["pairs"]) + 6, "topic_order": list(topics).index(key[1]),
                    "topic": topics[key[1]], "run": time_utc,
                })
            else:
                assert not details
            error = row.get("error", "")
            result["pairs"].append([
                stamp, *key, "Оценён" if ok else "Ошибка", None if ok else failure(error), error or None,
                num(row, "attempts") or (1 if key in raw_by_key else None), row.get("returned_model") or None,
                *(num(row, key) for key in ("returned", "valid", "unique_valid", "flagged",
                                             "name_exact", "name_same_connectivity", "name_mismatch", "name_unverified")),
            ])
        assert not assessed
        for key in sorted(raw_by_key.keys() - seen):
            records = raw_by_key[key]
            reply, _ = max(records, key=lambda item: item[0].get("attempts") or 1)
            diagnosis, _ = parse_raw(reply)
            result["pairs"].append([
                stamp, *key, "Без итоговой строки", diagnosis,
                "Есть исходный ответ. Запись в metrics.csv отсутствует.",
                reply.get("attempts") or 1, reply.get("returned_model"), *([None] * 8),
            ])
        result["runs"].append([stamp, time_utc])

    result["success"].sort(key=lambda row: (row["topic_order"], row["run"], row["pair_row"]))
    return result

def export_workbook(root, template, output):
    """Пересобрать книгу по сохранённым CSV и JSON."""
    from copy import copy
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    data = collect_results(root)
    book = load_workbook(template)
    counts = Counter(tuple(row[:4]) for row in data["molecules"]
                     if row[9] and row[9] == row[8].replace(" ", ""))

    def put(sheet, row, values, start=2):
        for col, value in enumerate(values, start):
            cell = sheet.cell(row, col)
            cell.value = value
            if isinstance(value, str) and value.startswith("="):
                cell.data_type = "s"

    def update_table(name, rows, width, percentages=()):
        sheet = book[name]
        styles = [copy(sheet.cell(7, col)._style) for col in range(2, width+2)]
        if sheet.max_row > 5:
            sheet.delete_rows(6, sheet.max_row-5)
        for row, values in enumerate(rows, 6):
            put(sheet, row, values)
            for col, style in enumerate(styles, 2):
                sheet.cell(row, col)._style = copy(style)
            for col in percentages:
                sheet.cell(row, col).number_format = "0.0%"
        table = next(iter(sheet.tables.values()))
        table.ref = f"B5:{get_column_letter(width+1)}{5+len(rows)}"
        if table.autoFilter is not None:
            table.autoFilter.ref = table.ref

    pair_rows = []
    for row in data["pairs"]:
        total, valid, unique = row[9:12]
        matched = counts[tuple(row[:4])] if total else None
        def rate(n, denominator):
            return n / denominator if denominator else "n.a."
        pair_rows.append([*row, rate(valid, total), rate(unique, valid), rate(unique, total),
                          matched, rate(matched, total)])
    update_table("Пары", pair_rows, 22, (19, 20, 21, 23))
    update_table("Молекулы", data["molecules"], 16)
    update_table("Ответы", data["raw"], 11)

    sheet = book["Сводка"]
    styles = {r: [copy(sheet.cell(r,c)._style) for c in range(2,14)]
              for r in (11,30,31,32,40)}
    section = [sheet.cell(31,c).value for c in range(2,8)]
    sheet.delete_rows(11, sheet.max_row-10)
    def summary_row(row, values, style_row):
        put(sheet,row,values)
        for col, style in enumerate(styles[style_row],2):
            sheet.cell(row,col)._style = copy(style)
    status = Counter(row[4] for row in pair_rows)
    put(sheet,7,[len(data["runs"]),status["Оценён"],status["Ошибка"],
                 status["Без итоговой строки"],len(data["molecules"]),
                 sum(row[10] or 0 for row in pair_rows),sum(row[12] or 0 for row in pair_rows)])
    for index, item in enumerate(data["success"],11):
        row = pair_rows[item["pair_row"]-6]
        summary_row(index,[item["topic"],item["run"],row[3],
                           *(row[i] for i in (10,11,17,18,12,15,13,20,21))],11)
        for col in (7,8,13):
            sheet.cell(index,col).number_format = "0.0%"
    start = 12 + len(data["success"])
    summary_row(start,["Итоги по прогонам"],30)
    summary_row(start+1,section,31)
    pair_status = Counter((row[0],row[4]) for row in pair_rows)
    raw_count = Counter(row[0] for row in data["raw"])
    for index, (stamp,time_utc) in enumerate(data["runs"],start+2):
        summary_row(index,[stamp,time_utc,*(pair_status[stamp,label]
            for label in ("Оценён","Ошибка","Без итоговой строки")),raw_count[stamp]],32)
    summary_row(start+3+len(data["runs"]),[
        "Формула совпала при равенстве формулы RDKit и формулы модели после удаления пробелов. Доля от всех записей набора."
    ],40)
    book.save(output)
    return output
