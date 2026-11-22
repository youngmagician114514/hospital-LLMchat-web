"""Generate a local report from persisted artifacts; no model scores are hardcoded."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    process = out / "process"

    def read(path):
        return json.loads((process/path).read_text(encoding="utf-8"))

    audit = read("data/audit.json")
    training = read("runs/qwen3-8b-lora-r16/summary.json")
    selection = read("results/model_selection_final.json")
    smoke = read("results/deployment_smoke.json")
    supplement = read("results/supplement_metrics.json")
    names = {"base-test-rp110": "原始模型零示例", "base-fewshot-test": "原始模型七示例", "retrieval-test": "训练病例检索", "sft-test-final": "SFT 模型"}
    reports = {label: read("results/"+label+"/metrics.json") for label in names}
    pct = lambda v: f"{100*v:.1f}%"
    lines = ["# 颈椎病模型训练与评测报告", "", "已完成 Qwen3-8B 的 LoRA SFT、独立病例测试、权重合并和接口验收。交付版本为 qwen3-8b-tcm-v1，选择第 2 轮检查点。模型输出西医诊断、主证、兼证和方药四项。", "",
        "测试结果显示，模型可以按本项目的诊断和证型标签输出，但方药药味与原处方的匹配仍有限。训练数据只覆盖颈椎病，不将本次结果外推为其他疾病、通用问诊或临床疗效。", "",
        "## 交付位置", "", "服务器：`ssh -p 30461 root@10.127.48.252`。工作目录：`/workspace/lwb/tcm-sft`。", "",
        "- 独立 BF16 权重：`delivery/qwen3-8b-tcm-v1-bf16/`，约 16.5 GB。", "- LoRA 适配器：[下载压缩包](qwen3-8b-tcm-v1-adapter.tar.gz)，需要配合 Qwen3-8B 基座加载。", "- 普通与 SSE 接口：`scripts/serve.py`；运行说明见 `training/tcm_sft/README.md`。", "- 过程归档：[process-snapshot.tar.gz](process-snapshot.tar.gz)，包含去姓名数据、训练配置、日志、各检查点评测和逐例输出。", "- 方剂表：[formulas.json](process/data/formulas.json)。", "",
        "合并权重独立加载通过；普通响应与流式响应相同。验收后已停止临时推理服务，未替换原网站 API，也未留下常驻 GPU 推理进程。", "",
        "## 数据与参考文档", "",
        f"读取根目录的《病例数据.xlsx》全部 {audit['source_rows']} 条记录，删除 2 条完整重复记录，保留 {audit['retained']} 条。训练 {audit['splits']['train']['n']} 条，验证 {audit['splits']['dev']['n']} 条，测试 {audit['splits']['test']['n']} 条。按姓名和相同的去姓名输入联合分组，测试集有 82 个分组，与训练和验证集合不交叉。同名可能不是同一患者，采取保守分组。", "",
        "原表“舌、脉诊”一列全部为“颈椎病”，按实际内容恢复为中医诊断；舌脉采用“四诊信息”。8 条年龄未记录的病例保留缺失状态。发现一组相同输入、不同目标，保留两条并放在同一集合。原始 Excel 未修改。", "",
        "《施杞教授临证经验方20230301(1).docx》已读取，共 16 首经验方。提取了药味和原文克数，保存来源 SHA256。原方组成供独立查询，处方中的加减仍按原记录保留，没有用参考方补造病例标签或辨证理由。同名“方”和“汤”可查同一参考条目，药物炮制名不随意合并。", "",
        "旧转换脚本固定读取前 300 条，并只提取带 g 的药味。本轮重做全表转换，保留“克”、无单位剂量、经验方名及加减文本，避免将未被解析的处方误当成空处方。姓名、常见电话和证件号模式在上传训练服务器前移除；原始表格未上传。", "",
        "## 训练过程", "",
        f"从 `/yuanc/Models/Qwen3-8B` 只读加载 BF16 权重。两步试跑通过后正式训练 3 轮，耗时 {training['training']['train_runtime']:.1f} 秒；LoRA rank 16、alpha 32、dropout 0.05、学习率 1e-4、batch 4、梯度累积 4，使用 H100 80GB。可训练参数 43,646,976，占总参数约 0.53%。只计算回答部分损失，没有训练思维链。", "",
        f"训练序列上限 2048 tokens，实际训练样本最长 421 tokens，无截断。初始验证损失 {training['initial_validation']['eval_loss']:.4f}，第 3 轮验证损失 {training['selected_validation']['eval_loss']:.4f}。PyTorch 统计的训练峰值已分配显存 {training['peak_gpu_gib']:.2f} GiB，不等于整张卡全部占用，也不代表已经在 3090 上实测。", "",
        "最初的生成验证出现重复药味，完整保留这些输出和日志。统一使用 repetition_penalty=1.10 后重新比较三个检查点。交付条件增加验证集零输出上限命中；第 1、2、3 轮分别有 1、0、2 条命中，因此交付第 2 轮。任务分数权重、每轮分数和选择理由见 model_selection_final.json。", "",
        "早期自动控制器曾在交付前运行其他配置的测试。这些测试得分未用于选择检查点或解码参数，原始记录没有删除。最终模型与原始模型采用相同解码参数重新测试；检查点选择和生成质量条件来自验证集。最终配置确定后没有再根据测试结果训练或改选模型。", "",
        "## 独立测试结果", "",
        "同一组 107 条测试病例。下表为严格记录匹配，百分比形式的 F1 不等于准确率。零示例基座没有对齐本地证型标签，因此另外加入七示例基座和检索对照：七示例按训练集原始顺序、每种证型取第一条，未依据测试成绩挑选；检索对照仅用训练病例拟合字符 TF-IDF 并复制最近病例目标。", "",
        "| 指标 | 原始零示例 | 原始七示例 | 病例检索 | SFT |", "|---|---:|---:|---:|---:|"]
    for label, metric in [("西医诊断严格一致", "western_exact"), ("主兼证组合一致", "syndrome_combination_exact"), ("显式药味 micro F1", "explicit_herb_micro_f1"), ("药名剂量单位 micro F1", "dose_pair_micro_f1"), ("处方字符 LCS F1", "prescription_character_lcs_f1"), ("四项标签完整", "format_complete")]:
        lines.append("| "+label+" | "+" | ".join(pct(reports[k]["metrics"][metric]) for k in names)+" |")
    lines += ["", "原始模型的零示例严格诊断得分较低，包含“颈椎病（神经根型）”等顺序差异和只输出“颈椎病”的粗分类，不应解释为完全没有诊断能力。下面单列有限别名归一结果：只处理亚型前后顺序、同名方与汤，不将泛称颈椎病升级为具体亚型。", "",
        "| 指标 | 原始零示例 | 原始七示例 | 病例检索 | SFT |", "|---|---:|---:|---:|---:|"]
    for label, key in [("西医亚型别名归一", "western_alias_accuracy"), ("经验方名别名归一", "formula_alias_accuracy")]:
        lines.append("| "+label+" | "+" | ".join(pct(supplement["alias_scores"][k][key]) for k in names)+" |")
    sft = reports["sft-test-final"]
    ci = sft["metrics"]["patient_cluster_bootstrap_95ci"]
    lines += ["", f"经验方名归一的分母为 {supplement['alias_scores']['sft-test-final']['formula_alias_eligible_n']} 条有参考方名的原处方，不是全部 107 条。药味指标只比较明确写出的药名与数字，不暗中展开原方；未标单位的数字仍按单位未明处理。",
        "", f"SFT 西医严格一致率的患者分组 bootstrap 95% 区间为 {pct(ci['western_exact'][0])}～{pct(ci['western_exact'][1])}；主兼证组合为 {pct(ci['syndrome_combination_exact'][0])}～{pct(ci['syndrome_combination_exact'][1])}。使用 2000 次重采样，种子 42。各对照的配对差异区间保存在 supplement_metrics.json。", "",
        "主证单项一致率为 "+pct(sft['metrics']['main_syndrome_exact'])+"，但这里主证主要只有气血失和、气滞血瘀两种，不能把这个数字当成七类辨证准确率。七类组合结果如下。", "",
        "| 记录证型 | 测试数 | 正确数 | 组合一致率 |", "|---|---:|---:|---:|"]
    for label, r in sft["metrics"]["syndrome_per_class"].items():
        lines.append(f"| {label} | {r['n']} | {r['correct']} | {pct(r['accuracy'])} |")
    lines += ["", "肾阳不足、湿热内蕴、痰湿内蕴、肝经失畅等小类在这次测试中未正确识别，单类样本只有 2～7 条。方药药味匹配也未超过病例检索，不能据此认为模型已经学会稳定的个体化加减与剂量。后续若继续训练，优先补充这些小类的完整病例、统一处方标注并开展医生盲评。", "",
        "## 接口验收", "",
        f"在合并权重上执行虚构病例连接测试：普通输出 {smoke['ordinary_completion_tokens']} tokens，用时 {smoke['ordinary_seconds']:.2f} 秒；流式首段约 {smoke['sse_first_content_seconds']:.3f} 秒，收到 {smoke['sse_chunks']} 个正文片段，正文与普通接口一致。16 首方剂查询通过，调身通痹方返回 17 味原方药物。以上为 H100 单条测试，不是 3090 或并发性能结果。最终测试集中命中输出上限 {sft['hit_token_limit_n']} 条。", "",
        "## 过程文件索引", "",
        "- [数据审计](process/data/audit.json)", "- [训练汇总](process/runs/qwen3-8b-lora-r16/summary.json)", "- [逐步训练日志](process/runs/qwen3-8b-lora-r16/events.jsonl)", "- [最终模型选择](process/results/model_selection_final.json)", "- [完整测试指标](process/results/sft-test-final/metrics.json)", "- [逐病例生成与得分](process/results/sft-test-final/predictions.jsonl)", "- [接口验收](process/results/deployment_smoke.json)", "- [补充匹配与配对区间](process/results/supplement_metrics.json)", "", "![训练损失与评测对照](training_and_evaluation.png)", ""]
    (out/"训练与评测报告.md").write_text("\n".join(lines), encoding="utf-8")
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        plt.rcParams["font.family"] = FontProperties(fname=str(font_path)).get_name()
    events = [json.loads(line) for line in (process/"runs/qwen3-8b-lora-r16/events.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    train_events = [r for r in events if "loss" in r]
    dev_events = [r for r in events if "eval_loss" in r]
    axes[0].plot([r["step"] for r in train_events], [r["loss"] for r in train_events], label="训练回答损失", color="#147d73")
    axes[0].plot([r["step"] for r in dev_events], [r["eval_loss"] for r in dev_events], "o-", label="验证回答损失", color="#cb7d38")
    axes[0].axvline(110, linestyle="--", color="#758a88", label="交付检查点")
    axes[0].set(xlabel="训练步数", ylabel="交叉熵损失", title="三轮训练过程")
    axes[0].legend(fontsize=9)
    positions = list(range(3))
    keys = ["western_exact", "syndrome_combination_exact", "explicit_herb_micro_f1"]
    for i, label in enumerate(["base-fewshot-test", "retrieval-test", "sft-test-final"]):
        axes[1].bar([p+(i-1)*0.25 for p in positions], [reports[label]["metrics"][k]*100 for k in keys], width=0.25,
                    label=names[label], color=["#a5b9c3", "#d9b77b", "#147d73"][i])
    axes[1].set_xticks(positions, ["西医诊断", "主兼证组合", "药味 F1"])
    axes[1].set(ylim=(0, 100), ylabel="严格匹配指标 %", title="107 条测试病例对照")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    fig.savefig(out/"training_and_evaluation.png", dpi=180)
    print(str(out/"训练与评测报告.md"))


if __name__ == "__main__":
    main()
