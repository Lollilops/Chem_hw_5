"""Два независимых теста выбора инструментов для A02."""
import json
from datetime import datetime, timezone
from pathlib import Path

from typing import Literal
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIError
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors as D, rdMolDescriptors as R

# Первые два инструмента нужны для InChIKey. Остальные наборы вложены.
FUNCTIONS = {
    "smiles_to_inchi": ("Стандартный InChI", Chem.MolToInchi),
    "inchi_to_inchikey": ("InChIKey из ранее полученного InChI той же молекулы", None),
    "canonical": ("Канонический изомерический SMILES", Chem.MolToSmiles),
    "formula": ("Молекулярная формула", R.CalcMolFormula),
    "mw": ("Средняя молекулярная масса, Да", D.MolWt),
    "logp": ("LogP по Wildman–Crippen", D.MolLogP),
    "hbd": ("Число доноров водородных связей", D.NumHDonors),
    "hba": ("Число акцепторов водородных связей", D.NumHAcceptors),
    "tpsa": ("Топологическая полярная поверхность", D.TPSA),
    "rings": ("Число колец", D.RingCount),
    "aromatic_rings": ("Число ароматических колец", D.NumAromaticRings),
    "rotatable": ("Число вращаемых связей", D.NumRotatableBonds),
    "heavy_atoms": ("Число тяжёлых атомов", D.HeavyAtomCount),
    "exact_mass": ("Моноизотопная масса", D.ExactMolWt),
    "charge": ("Суммарный формальный заряд", Chem.GetFormalCharge),
    "heteroatoms": ("Число гетероатомов", D.NumHeteroatoms),
    "fraction_sp3": ("Доля sp3-атомов углерода", D.FractionCSP3),
    "radicals": ("Число неспаренных электронов", D.NumRadicalElectrons),
    "valence": ("Число валентных электронов", D.NumValenceElectrons),
    "mr": ("Молярная рефракция", D.MolMR),
}
IDS = ("smiles_to_inchi", "inchi_to_inchikey")
RULE = ("mw", "logp", "hbd", "hba")
FIELDS = {1: ("canonical",), 2: IDS, 3: ("formula", "mw", "logp"), 4: RULE, 5: RULE}
TRIPLETS = (
    ("OCC", "CCCCCCCCCCCCCCCCCC", "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"),
    ("c1ccccc1", "C" * 38, "CCCCCCCCCCCCCCCCCC"),
    ("CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "O[C@H](CO)[C@@H](O)[C@H](O)[C@@H](O)CO"),
)
LIMIT = 20
SKILLS = ("list_skills", "load_skill")
THRESHOLDS = "Считай нарушения: MW > 500, LogP > 5, HBD > 5, HBA > 10."
QUESTIONS = {
    1: "Верни только канонический изомерический SMILES.",
    2: "Верни только InChIKey или INVALID для ошибочного SMILES.",
    3: 'Верни JSON с полями formula (строка), mw (средняя масса), logp (числа).',
    4: THRESHOLDS + ' Верни JSON с полями violations (число) и passes (true при ≤ 1 нарушении, иначе false).',
    5: THRESHOLDS + ' Сравни три молекулы. Верни JSON с полями violations (массив чисел в порядке A,B,C) '
       'и best (массив всех букв с минимумом нарушений в алфавитном порядке).',
}


def plan(cases, experiments=(2, 3), modes=("Direct", "Skill")):
    rows = []
    for mode in modes:
        if 2 in experiments:
            for size in (2, 5, 10, 20):
                for i, smiles in enumerate(cases, 1):
                    rows.append(dict(experiment=2, level=2, size=size, mode=mode,
                                     case=i, inputs={"A": smiles}))
        if 3 in experiments:
            for level in range(1, 6):
                for i, group in enumerate(TRIPLETS, 1):
                    # На уровнях 1–4 берём по одному участнику каждой тройки.
                    values = group if level == 5 else [group[i-1]]
                    rows.append(dict(experiment=3, level=level, size=20, mode=mode,
                                     case=i, inputs=dict(zip("ABC", values))))
    return rows


def parse(smiles):
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles)


def reference(task):
    """Эталон без участия агента и без чтения его трассы."""
    mols = [parse(s) for s in task["inputs"].values()]
    m, level = mols[0], task["level"]
    if level == 1:
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    if level == 2:
        return Chem.MolToInchiKey(m) if m is not None else "INVALID"
    if level == 3:
        return dict(formula=R.CalcMolFormula(m), mw=D.MolWt(m), logp=D.MolLogP(m))
    counts = [sum((D.MolWt(x) > 500, D.MolLogP(x) > 5, D.NumHDonors(x) > 5,
                   D.NumHAcceptors(x) > 10)) for x in mols]
    if level == 4:
        return dict(violations=counts[0], passes=counts[0] <= 1)
    return dict(violations=counts, best=[k for k, v in zip("ABC", counts) if v == min(counts)])


def required(task):
    fields = FIELDS[task["level"]]
    if task["level"] == 2 and parse(task["inputs"]["A"]) is None:
        fields = IDS[:1]
    return [(f, k) for k in task["inputs"] for f in fields]


SKILL_FILE = Path(__file__).resolve().parent / "skills/molecular-analysis/SKILL.md"


@tool
def list_skills() -> str:
    """Список доступных научных инструкций."""
    return "molecular-analysis: идентификаторы и физико-химические свойства молекул"


@tool
def load_skill() -> str:
    """Прочитать инструкцию molecular-analysis из SKILL.md."""
    return SKILL_FILE.read_text(encoding="utf-8")


class Session:
    def __init__(self, task):
        self.task = task
        self.trace = []
        self.inchi = {}
        self.mols = {k: parse(v) for k, v in task["inputs"].items()}
        self.names = list(FUNCTIONS)[:task["size"]]
        self.simple = task["experiment"] == 1
        self.tools = [self.chemical_tool(name) for name in self.names]
        if task["mode"] == "Skill":
            self.tools.extend([list_skills, load_skill])
        self.registry = {t.name: t for t in self.tools}

    def chemical_tool(self, name):
        description = FUNCTIONS[name][0]
        if self.simple:
            @tool(name, description=description)
            def single() -> str:
                return self.compute(name, "A")
            return single

        @tool(name, description=description)
        def descriptor(id: Literal[tuple(self.mols)]) -> str:
            return self.compute(name, id)
        return descriptor

    def compute(self, name, key):
        mol = self.mols[key]
        if name == IDS[1]:
            return Chem.InchiToInchiKey(self.inchi[key]) if key in self.inchi else "ERROR: нет InChI"
        if mol is None:
            return "INVALID"
        value = str(FUNCTIONS[name][1](mol))
        if name == IDS[0]:
            self.inchi[key] = value
        return value

    def allowed(self, name, args):
        if name not in self.registry or not isinstance(args, dict):
            return False
        if self.simple or name in SKILLS:
            return not args
        return set(args) == {"id"} and isinstance(args["id"], str) and args["id"] in self.mols

    def record(self, name, args, value):
        key = args.get("id") if isinstance(args, dict) else None
        self.trace.append(dict(tool=name, args=json.dumps(args, ensure_ascii=False),
                               molecule=key, result=value))
        return value

    def call(self, name, raw):
        args = json.loads(raw)
        value = self.registry[name].invoke(args) if self.allowed(name, args) else "ERROR: вызов отклонён"
        return self.record(name, args, value)


def identity_session(smiles, mode):
    return Session(dict(experiment=1, mode=mode, level=2, size=2, inputs={"A": smiles}))


def identity_result(session, result):
    answer, status, turns = result
    return answer, [(s["tool"], s["result"]) for s in session.trace], turns, status


def control(session):
    """Детерминированный маршрут. Итог строится только по ответам инструментов."""
    task = session.task
    if task["mode"] == "Skill":
        for name in SKILLS:
            session.call(name, "{}")
    values = {k: {} for k in task["inputs"]}
    for name, k in required(task):
        values[k][name] = session.call(name, json.dumps({"id": k}))
    a = values["A"]
    if task["level"] <= 2:
        return list(a.values())[-1]
    if task["level"] == 3:
        return json.dumps(dict(formula=a["formula"], mw=float(a["mw"]), logp=float(a["logp"])))
    counts = [sum(float(row[name]) > limit for name, limit in zip(RULE, (500, 5, 5, 10)))
              for row in values.values()]
    if task["level"] == 4:
        return json.dumps(dict(violations=counts[0], passes=counts[0] < 2))
    winners = [k for k, count in zip(values, counts) if count == min(counts)]
    return json.dumps(dict(violations=counts, best=winners))


def chat_models(models, key, base_url):
    if not key:
        raise RuntimeError("Укажите OPENAI_API_KEY в .env")
    return {model: ChatOpenAI(model=model, api_key=key, base_url=base_url,
                               timeout=90, max_retries=0, max_tokens=2048,
                               use_responses_api=False) for model in models.values()}


class StopAgent(Exception):
    """Достигнут лимит одной задачи."""


def ask(client, model, session):
    task = session.task
    limit = 6 if session.simple else LIMIT
    turns = 0
    system = "Используй инструменты для расчёта. Не добавляй пояснения и Markdown."
    if session.simple:
        prompt = "Определи InChIKey для SMILES " + task["inputs"]["A"] + ". " + QUESTIONS[2]
    else:
        system += " Для каждого свойства каждой молекулы передавай её id химическому инструменту."
        prompt = QUESTIONS[task["level"]] + " SMILES: " + json.dumps(task["inputs"])
    if task["mode"] == "Skill":
        system += " Сначала вызови list_skills и load_skill без аргументов и следуй инструкции."

    @wrap_model_call
    def count_turns(request, handler):
        nonlocal turns
        if turns >= limit + 1:
            raise StopAgent("turn_limit")
        turns += 1
        response = handler(request)
        msg = response.result[-1]
        if msg.response_metadata.get("finish_reason") == "length":
            raise StopAgent("length")
        if msg.invalid_tool_calls:
            raise StopAgent("invalid_tool_call")
        return response

    @wrap_tool_call
    def record_call(request, handler):
        if len(session.trace) >= limit:
            raise StopAgent("tool_limit")
        call = request.tool_call
        name, args = call["name"], call["args"]
        if session.allowed(name, args):
            result = handler(request)
        else:
            result = ToolMessage(content="ERROR: проверь название и аргументы",
                                 tool_call_id=call["id"], name=name, status="error")
        session.record(name, args, result.content)
        return result

    agent = create_agent(client[model], 
                         tools=session.tools, 
                         system_prompt=system,
                         middleware=[count_turns, record_call])
    try:
        # Зависимые вызовы одного сообщения должны выполняться последовательно.
        state = agent.invoke({"messages": [{"role": "user", "content": prompt}]},
                             config={"max_concurrency": 1, "recursion_limit": 8*limit+15})
    except StopAgent as exc:
        return "", str(exc), turns
    except APIError as exc:
        code = getattr(exc, "status_code", None)
        status = "APIConnectionError" if isinstance(exc, APIConnectionError) else type(exc).__name__
        return "", f"HTTP {code}" if code else status, turns
    answer = state["messages"][-1].text.strip()
    return answer, "ok" if answer else "empty", turns


def matches(answer, gold):
    if isinstance(gold, str):
        return answer == gold
    try:
        data = json.loads(answer)
    except ValueError:
        return False
    if not isinstance(data, dict) or data.keys() != gold.keys():
        return False
    if "mw" in gold:
        return data["formula"] == gold["formula"] and all(
            type(data[k]) in (int, float) and abs(data[k] - gold[k]) <= 0.01 for k in ("mw", "logp"))
    # Строго различаем логические значения и целые числа.
    return json.dumps(data, sort_keys=True) == json.dumps(gold, sort_keys=True)


def evaluate(session, answer, status, turns):
    task, trace = session.task, session.trace
    gold = reference(task)
    need = set(required(task))
    prefix = list(SKILLS) if task["mode"] == "Skill" else []
    names = [s["tool"] for s in trace]
    used = set()
    for s in trace:
        pair = (s["tool"], s["molecule"])
        s["useful"] = (pair in need and pair not in used and not s["result"].startswith("ERROR"))
        if s["useful"]:
            used.add(pair)
    chem = sum(n not in SKILLS for n in names)
    errors = sum(s["result"].startswith("ERROR") for s in trace)
    correct = status == "ok" and matches(answer, gold)
    clean = names[:len(prefix)] == prefix and len(trace) == len(need) + len(prefix) and not errors
    return dict(**task, gold=gold, answer=answer, status=status, turns=turns,
                exact=correct, success=correct and clean and used == need,
                minimum=len(need), calls=len(trace), chem=chem, skills=len(trace)-chem,
                extra=chem-len(used), missing=len(need-used), errors=errors,
                precision=len(used)/chem if chem else None, trace=trace)


def run(folder, tasks, models=None, client=None, repeats=1):
    if client is None:
        models = {"Контроль": "RDKit " + rdBase.rdkitVersion}
    if not tasks or not models or repeats < 1:
        raise ValueError("Проверьте план и список моделей")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ.jsonl")
    with file.open("x", encoding="utf-8") as out:
        for provider, model in models.items():
            print(provider, model, flush=True)
            for i in range(len(tasks)*repeats):
                session = Session(tasks[i % len(tasks)])
                result = ask(client, model, session) if client is not None else (control(session), "ok", 0)
                row = evaluate(session, *result)
                row.update(engine="LangChain", provider=provider, model=model, repeat=i//len(tasks)+1)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                if row["status"] in {"APIConnectionError", "HTTP 401", "HTTP 402", "HTTP 403", "HTTP 429"}:
                    print("Остановлено:", row["status"])
                    return file
                if row["status"] in {"HTTP 400", "HTTP 404"}:
                    print("Пропускаем оставшиеся задачи модели:", row["status"])
                    break
    return file


def report(folder, save=True):
    rows, steps = [], []
    for path in sorted(Path(folder).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            keys = {k: row[k] for k in ("provider", "model", "experiment", "level", "size", "mode", "case", "repeat")}
            keys = dict(run=path.stem, engine=row.get("engine", "Предыдущая версия"), **keys)
            for i, step in enumerate(row.pop("trace"), 1):
                steps.append(dict(**keys, step=i, **step))
            for k in ("inputs", "gold"):
                row[k] = json.dumps(row[k], ensure_ascii=False) if isinstance(row[k], dict) else row[k]
            rows.append({**keys, **row})
    if not rows:
        raise ValueError("Сначала выполните локальный контроль")
    df = pd.DataFrame(rows)
    groups = ["run", "engine", "provider", "model", "experiment", "mode", "size", "level"]
    summary = (df.assign(done=df.status.eq("ok"))
               .groupby(groups, as_index=False)
               .agg(tasks=("case", "size"), completed=("done", "sum"),
                    accuracy=("exact", "mean"), success_rate=("success", "mean"),
                    selection=("precision", "mean"), mean_calls=("calls", "mean"),
                    mean_extra=("extra", "mean"), mean_missing=("missing", "mean"),
                    mean_turns=("turns", "mean")))
    if save:
        write_excel(Path(folder).parent / "A02_experiments.xlsx", summary, df, pd.DataFrame(steps))
    return summary


def write_excel(path, summary, data, steps):
    from openpyxl.styles import Font, PatternFill
    labels = dict(engine="Реализация", run="Прогон UTC", provider="Провайдер", model="Модель", experiment="Опыт",
                  level="Уровень", size="Доступно RDKit", mode="Режим", case="Пример", repeat="Повтор",
                  inputs="SMILES", gold="Эталон", answer="Ответ", status="Статус", turns="Запросы",
                  exact="Верно", success="Успех", minimum="Минимум RDKit", calls="Вызовы",
                  chem="Вызовы RDKit", skills="Вызовы Skill", extra="Лишние", missing="Пропущено",
                  errors="Ошибки", precision="Доля полезных", step="Шаг", tool="Инструмент",
                  args="Аргументы", molecule="Молекула", result="Результат", useful="Полезный вызов RDKit",
                  tasks="Задач", completed="Ответов", accuracy="Точность", success_rate="Успех",
                  selection="Доля полезных", mean_calls="Ср. вызовы", mean_extra="Ср. лишние",
                  mean_missing="Ср. пропуски", mean_turns="Ср. запросы")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for title, table in [("Выбор инструментов", summary[summary.experiment == 2]),
                             ("Сложность", summary[summary.experiment == 3]),
                             ("Задачи", data), ("Вызовы", steps)]:
            if table.empty:
                continue
            table.rename(columns=labels).to_excel(writer, sheet_name=title, index=False)
            sheet = writer.sheets[title]
            sheet.freeze_panes = "D2"
            sheet.auto_filter.ref = sheet.dimensions
            for key, col in zip(table.columns, sheet.columns):
                col[0].font = Font(bold=True, color="FFFFFF")
                col[0].fill = PatternFill("solid", fgColor="185269")
                sheet.column_dimensions[col[0].column_letter].width = min(65, 5 + max(len(str(x.value)) for x in col))
                for cell in col[1:]:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
                    elif key in ("accuracy", "success_rate", "selection", "precision"):
                        cell.number_format = "0.0%"
                    elif key.startswith("mean_"):
                        cell.number_format = "0.00"
