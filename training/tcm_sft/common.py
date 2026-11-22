"""Shared inference contract, parsing and reproducible dataset I/O."""
import json
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "根据颈椎病病例给出诊断、辨证和方药。按以下四行输出：\n"
    "西医诊断：\n主证：\n兼证：\n方药：\n"
    "无明确兼证时写“无”。方药可使用经验方名称及加减，或逐味处方。"
    "保留药物炮制名称，不补写不明确的剂量。"
)
LABELS = ("西医诊断", "主证", "兼证", "方药")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def messages(case):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "病例：\n" + case["introduction"]}]


def prompt_text(tokenizer, case):
    return tokenizer.apply_chat_template(messages(case), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def answer_text(case):
    g = case["gold"]
    return "\n".join(("西医诊断：" + g["western_diagnosis"], "主证：" + g["main_syndrome"],
                      "兼证：" + ("、".join(g["secondary_syndromes"]) or "无"), "方药：" + g["prescription_raw"]))


def parse_output(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    pattern = re.compile(r"(?:^|\n)\s*(?:\*\*)?(西医诊断|主证|兼证|方药)(?:\*\*)?\s*[：:]")
    matches = list(pattern.finditer(text))
    fields = {}
    for i, m in enumerate(matches):
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        fields[m.group(1)] = text[m.end():end].strip().strip("* ")
    return {"western_diagnosis": fields.get("西医诊断", ""), "main_syndrome": fields.get("主证", ""),
            "secondary_syndromes": [v.strip() for v in re.split(r"[、，,;；]", fields.get("兼证", ""))
                                    if v.strip() not in ("", "无", "无明确兼证", "未明确", "无兼证")],
            "prescription_raw": fields.get("方药", ""), "format_complete": all(k in fields for k in LABELS)}


def norm(text):
    return re.sub(r"[\s。；;，,、：:（）()\[\]【】*]", "", str(text))


def syndrome_norm(text):
    return norm(text).removesuffix("型")


def prescription_items(text):
    """Extract explicit herb-number pairs; unmarked units stay unspecified."""
    text = str(text).replace("Ｇ", "g").replace("ｇ", "g")
    items = []
    for m in re.finditer(r"([\u4e00-\u9fff]+(?:[（(][^）)\d]{1,10}[）)])?(?:各)?)\s*(\d+(?:\.\d+)?)\s*(克|[gG]|毫克|mg)?", text):
        herb = m.group(1)
        items.append({"herb": herb, "dose": float(m.group(2)), "unit": "g" if m.group(3) in ("克", "g", "G") else (m.group(3) or "unspecified")})
    return items


def formula_name(text, formulas):
    hits = [name for name in formulas if name in text]
    return max(hits, key=len) if hits else None


def formula_reference_name(text, formulas):
    """Explicit suffix alias only: 同名方 and 同名汤 share the reference entry."""
    exact = formula_name(text, formulas)
    if exact:
        return exact
    aliases = [name for name in formulas if name.endswith("方") and name[:-1]+"汤" in text]
    return max(aliases, key=len) if aliases else None
