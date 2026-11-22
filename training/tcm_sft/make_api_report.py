"""Compare fixed CPA prompt conditions with frozen local-model results."""
import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from common import read_jsonl, write_json, formula_reference_name, prescription_items
from supplement_metrics import western_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    api = root/"cpa-ecnu-max"
    protocol = json.loads((api/"protocol.json").read_text(encoding="utf-8"))
    formulas = json.loads((root/"process/data/formulas.json").read_text(encoding="utf-8"))
    comparison = {}
    labels = {"sft": "Qwen3-8B SFT", "zero": "CPA 原提示", "seven": "CPA 七示例", "clinic": "CPA 七示例及本地参考"}
    if (api/"thinking/clinic/metrics.json").exists():
        labels["thinking"] = "CPA 本地参考及低强度思考"
    for condition in labels:
        folder = (root/"process/results/sft-test-final" if condition == "sft" else
                  api/"thinking/clinic" if condition == "thinking" else api/condition)
        metric = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        rows = read_jsonl(folder/"predictions.jsonl")
        alias_correct, eligible = 0, 0
        for row in rows:
            gold = formula_reference_name(row["gold"]["prescription_raw"], formulas)
            pred = formula_reference_name(row["prediction"]["prescription_raw"], formulas)
            eligible += int(gold is not None)
            alias_correct += int(gold is not None and gold == pred)
        comparison[condition] = {"label": labels[condition], "n": len(rows), "metrics": metric["metrics"],
            "western_alias_accuracy": sum(western_label(r["gold"]["western_diagnosis"]) == western_label(r["prediction"]["western_diagnosis"]) for r in rows)/len(rows),
            "formula_alias_accuracy": alias_correct/eligible, "formula_alias_eligible_n": eligible,
            "successful_calls": metric.get("successful_calls", len(rows)), "failed_calls": metric.get("failed_calls", 0),
            "returned_models": metric.get("returned_models", ["Qwen/Qwen3-8B + local LoRA"]),
            "finish_reason_length_n": metric.get("finish_reason_length_n", metric.get("hit_token_limit_n", 0)),
            "usage": metric.get("total_usage"),
            "total_reasoning_tokens": sum((((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or (r.get("usage") or {}).get("reasoning_tokens") or 0) for r in rows),
            "responses_with_reasoning": sum(r.get("reasoning_characters", 0) > 0 for r in rows),
            "prescriptions_with_numeric_herbs": sum(bool(prescription_items(r["prediction"]["prescription_raw"])) for r in rows),
            "median_request_seconds": statistics.median(r["seconds"] for r in rows) if condition != "sft" else None}
    write_json(api/"comparison.json", {"protocol": protocol, "thinking_protocol": json.loads((api/"thinking/protocol.json").read_text(encoding="utf-8")) if "thinking" in labels else None, "conditions": comparison})
    percent = lambda value: f"{value*100:.1f}%"
    text = ["# CPA ecnu max 对照评测", "",
        "使用与 Qwen3-8B SFT 相同的 107 条测试病例，比较 CPA ecnu-max 在三种固定提示条件下与原诊疗记录的一致性。请求发往用户指定的 CPA，不使用学校直连接口。三种提示在其批量结果产生前固定；随后追加相同本地参考提示的低强度思考对照，追加测试没有修改提示和测试标签。", "",
        "## 接口与测试条件", "",
        "请求模型名为 `ecnu-max`。用户标注底层为 dpsk-v4.1f；可验证的接口返回模型名为："+"、".join(sorted(set(name for k,r in comparison.items() if k != "sft" for name in r["returned_models"])))+"。返回字段没有细分版本标识，因此本报告按 CPA ecnu-max 记录。", "",
        "- 原提示：与 SFT 基座评测相同的四项输出要求。", "- 七示例：原提示加训练集中每种证型的第一条记录，共 7 条，与之前本地基座七示例完全相同。", "- 七示例及本地参考：增加训练集中的诊断与证型标签说明，以及 Word 文档的 16 首经验方原方组成。", "",
        "测试答案不进入任何请求。测试输入已移除姓名、常见电话及证件号模式；推理示例只来自训练集。测试期间没有更新模型、选择示例或根据结果修改提示。", "",
        "前三组条件均请求 temperature=0、最大输出 768 tokens、thinking disabled，共享最多 3 个并发请求。追加的低强度思考组使用同一七示例及本地参考提示，thinking enabled、reasoning_effort low，最大总输出 4096 tokens，不指定采样参数。思考组的预算更大，不能将两种模式当成相同推理成本。只记录思考内容长度和 reasoning token 用量，不保存或公开思考正文。Qwen 特有的 repetition_penalty 不假定 CPA 支持。API 各条件为一次完整测试，不代表重复调用方差已评估。", "",
        "## 评测结果", "",
        "| 指标 | "+" | ".join(labels.values())+" |", "|---|"+"---:|"*len(labels)]
    for label, key, normalized in [
        ("西医诊断严格一致率", "western_exact", False),
        ("西医亚型别名归一", "western_alias_accuracy", True),
        ("主兼证组合一致率", "syndrome_combination_exact", False),
        ("显式药味 micro F1", "explicit_herb_micro_f1", False),
        ("药名剂量单位 micro F1", "dose_pair_micro_f1", False),
        ("处方字符 LCS F1", "prescription_character_lcs_f1", False),
        ("方名别名归一一致率", "formula_alias_accuracy", True),
        ("四项标签完整率", "format_complete", False)]:
        values = [r[key] if normalized else r["metrics"][key] for r in comparison.values()]
        text.append("| "+label+" | "+" | ".join(percent(v) for v in values)+" |")
    text += ["", "西医亚型只归一明确的前后顺序变化，如“颈椎病（神经根型）”与“神经根型颈椎病”。泛称“颈椎病”不自动算成某个亚型。方名只合并同名方、汤后缀，分母为原处方含参考方名的 96 条。药味与剂量保持此前严格指标，不把推理时提供的原方成分暗中展开后加入得分。", "",
        "药味 F1 比较处方中明确写出的药名与数字。参考方名加加减和完整逐味处方的表达不同，因而不能只看药味 F1 判断处方临床合理性。所有指标衡量与记录的一致性，不是医生盲评的医学正确率。", "",
        "原提示组的严格指标为零，主要涉及输出与本项目字段口径不同：它把症状写入主证，诊断使用泛称或亚型的另一种语序，药物建议缺少数字剂量。该结果说明原提示不能直接满足这套结构化标签要求，不能解释成模型没有医学能力。亚型别名归一后的西医诊断结果另列。", "",
        "## 各类证型结果", "",
        "| 记录证型 | 数量 | "+" | ".join(labels.values())+" |", "|---|---:|"+"---:|"*len(labels)]
    for name, entry in comparison["sft"]["metrics"]["syndrome_per_class"].items():
        text.append("| "+name+" | "+str(entry["n"])+" | "+" | ".join(percent(r["metrics"]["syndrome_per_class"][name]["accuracy"]) for r in comparison.values())+" |")
    text += ["", "## 请求完整性与耗时", "",
        "| 条件 | 成功请求 | 失败请求 | 长度上限命中 | 单请求耗时中位数 | 思考 tokens 总数 |", "|---|---:|---:|---:|---:|---:|"]
    for condition, row in comparison.items():
        if condition == "sft":
            continue
        text.append(f"| {row['label']} | {row['successful_calls']} | {row['failed_calls']} | {row['finish_reason_length_n']} | {row['median_request_seconds']:.2f} 秒 | {row['total_reasoning_tokens']} |")
    text += ["", "请求失败按空输出纳入完整 107 条的分母，并单独显示失败数。耗时包含 CPA、网络和上游推理，不宜与 H100 的本机生成速度直接比较。", "",
        "## 接下来怎么做", "",
        "本次提示和思考条件用于比较通用 API、训练示例和本地参考的作用，不据此修改已冻结的测试标签。SFT 与 API 的原始输出都保留，后续医生可以对同一病例进行匿名对照复核。", ""]
    if "thinking" in comparison:
        text += [f"思考组 {comparison['thinking']['responses_with_reasoning']}/107 条返回了非空思考字段，没有保存思考正文。本轮思考组的方药多为方名加减，只有 {comparison['thinking']['prescriptions_with_numeric_herbs']}/107 条包含可提取的药名和数字；相同提示关闭思考时为 {comparison['clinic']['prescriptions_with_numeric_herbs']}/107 条。显式药味与剂量分数的下降同时受到这种表达变化影响。方名一致率可作为另一项对照，仍需要结合原始输出判断。", ""]
    detail_path = api/"test_input_detail_audit.json"
    if detail_path.exists():
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        exam = detail["查体"]
        absent = sum(n for value,n in exam["common_brief_values"] if value == "无明确异常查体记录")
        text += [f"输入信息需要先补齐：107 条测试病例中有 {absent} 条的查体字段为“无明确异常查体记录”，查体文本中位数仅 {exam['median_characters']:g} 个字符。四诊文本中位数为 {detail['中医四诊信息']['median_characters']:g} 个字符。这些是实际输入的统计，未根据模型结果回填缺失资料。", ""]
    text += ["建议下一轮按以下顺序推进：从原始病程和检查资料补全真实输入；统一证型和处方的结构化标注，明确原方、加减、炮制名、数值与单位；对少数证型补足病例；请医生核对一批独立测试病例及各模型方药。完成这些步骤后，再做下一轮 SFT 或用 API 辅助整理训练样本。", "",
        "## 结果文件", "", "- [完整比较 JSON](comparison.json)", "- [固定测试协议](protocol.json)",
        "- [原提示逐例输出](zero/predictions.jsonl)", "- [七示例逐例输出](seven/predictions.jsonl)",
        "- [七示例及参考逐例输出](clinic/predictions.jsonl)", "- [开启低强度思考逐例输出](thinking/clinic/predictions.jsonl)", "", "![CPA 对照结果](comparison.png)", ""]
    (api/"CPA评测报告.md").write_text("\n".join(text), encoding="utf-8")
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    keys = ["western_exact", "syndrome_combination_exact", "explicit_herb_micro_f1"]
    for i, (condition, row) in enumerate(comparison.items()):
        ax.bar([j+(i-(len(comparison)-1)/2)*0.16 for j in range(3)], [100*row["metrics"][key] for key in keys], width=0.16,
               label=row["label"], color=["#147d73", "#b3bdc6", "#d8b87b", "#6099bd", "#a97796"][i])
    ax.set_xticks(range(3), ["西医诊断严格一致", "主兼证组合一致", "显式药味 F1"])
    ax.set(ylim=(0, 100), ylabel="与记录匹配的指标 %", title="107 条相同测试病例的模型与提示对照")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(api/"comparison.png", dpi=180)
    print(json.dumps({k: {"western": r["metrics"]["western_exact"], "syndrome": r["metrics"]["syndrome_combination_exact"],
                      "herbs": r["metrics"]["explicit_herb_micro_f1"], "formula": r["formula_alias_accuracy"]} for k,r in comparison.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
