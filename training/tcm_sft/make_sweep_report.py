"""Build a parameter-search report from frozen validation selections and tests."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from common import read_jsonl, write_json, formula_reference_name
from alias_scoring import alias_counts as alias, ALIAS_KEY


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paired(new, old, formulas):
    by_id={r["id"]:r for r in old}
    assert len(new)==len(old)==107 and set(r["id"] for r in new)==set(by_id)
    groups=collections.defaultdict(list)
    keys=["western_exact","syndrome_combination_exact","prescription_character_lcs_f1",
          "formula_alias_accuracy","explicit_herb_micro_f1","dose_pair_micro_f1"]

    def vector(row):
        s=row["scores"]
        gold=formula_reference_name(row["gold"]["prescription_raw"],formulas)
        pred=formula_reference_name(row["prediction"]["prescription_raw"],formulas)
        return [s[k] for k in keys[:3]]+[int(gold is not None and gold==pred),int(gold is not None)]+[
            s[prefix+"_"+k] for prefix in ["explicit_herb","dose_pair"] for k in ["tp","fp","fn"]]+[1]

    for r in new:
        before=by_id[r["id"]]
        assert r["gold"]==before["gold"] and r["split_group"]==before["split_group"]
        groups[r["split_group"]].append([vector(r),vector(before)])
    values=np.array([np.sum(v,axis=0) for v in groups.values()],dtype=float)
    rng=np.random.default_rng(42)
    samples=values[rng.integers(0,len(values),(2000,len(values)))].sum(axis=1)

    def estimates(total):
        ratio=lambda a,b:np.divide(a,b,out=np.zeros_like(a),where=b!=0)
        columns=[ratio(total[...,i],total[...,11]) for i in range(3)]
        columns.append(ratio(total[...,3],total[...,4]))
        for i in [5,8]:
            columns.append(ratio(2*total[...,i],2*total[...,i]+total[...,i+1]+total[...,i+2]))
        return np.stack(columns,axis=-1)

    scores=estimates(values.sum(axis=0));boots=estimates(samples)
    return {k:{"difference":float(scores[0,i]-scores[1,i]),
               "patient_group_bootstrap_95ci":np.quantile(boots[:,0,i]-boots[:,1,i],[.025,.975]).tolist()}
            for i,k in enumerate(keys)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--data",required=True)
    args=ap.parse_args()
    root=Path(args.root)
    protocol=load(root/"protocol.json")
    revised = ALIAS_KEY in protocol["selection_weights"]
    formulas=load(Path(args.data)/"formulas.json")
    dev_formula_n = alias([{"gold": r["gold"], "prediction": r["gold"]}
                           for r in read_jsonl(Path(args.data)/"dev.jsonl")], formulas)["n"]
    screen=load(root/"screen.json")
    repeat=load(root/"repeat.json") if (root/"repeat.json").exists() else []
    final=load(root/"final_selection.json") if (root/"final_selection.json").exists() else None
    selected_rows=[]
    for run in screen:
        row={"config":run["config"],"seed":run["seed"],"selected":run["selected"]}
        summary=load(root/"runs"/run["run_id"]/"summary.json")
        row["resources"]={"train_seconds":summary["training"]["train_runtime"],
                          "peak_allocated_gib":summary["peak_gpu_gib"],
                          "trainable_parameters":summary["trainable_parameters"]}
        if run["selected"]:
            path=root/"validation"/run["run_id"]/("epoch"+str(run["selected"]["epoch"]))
            row["formula_alias"]=alias(read_jsonl(path/"predictions.jsonl"),formulas)
        selected_rows.append(row)
    tests={}
    for version in ["v1","v2"]:
        p=root/"test"/version
        if (p/"metrics.json").exists():
            rows=read_jsonl(p/"predictions.jsonl")
            tests[version]={"report":load(p/"metrics.json"),"formula_alias":alias(rows,formulas)}
    differences=paired(read_jsonl(root/"test/v2/predictions.jsonl"),read_jsonl(root/"test/v1/predictions.jsonl"),formulas) if len(tests)==2 else None
    aggregate={"protocol":protocol,"screen":selected_rows,"repeat":repeat,"selection":final,
               "tests":tests,"paired_v2_minus_v1":differences}
    write_json(root/"comparison.json",aggregate)
    p=lambda v:f"{v*100:.1f}%"
    lines=["# SFT 多参数实验与模型选择","",
        "本轮在相同病例划分上比较学习率、LoRA rank、dropout、有效 batch 和训练轮次。所有训练、生成评测和权重导出均串行使用 SSH 30461 服务器的 GPU 0。首轮数据、模型与结果保留，新实验单独保存。","",
        "## 实验设置","",
        "- 基座：官方 Qwen3-8B，五个权重分片重新核验。","- 数据：训练 867、验证 104、历史固定测试 107；文件哈希与首轮本地备份一致。",
        "- 训练：BF16 LoRA、回答部分损失、AdamW、cosine 调度、warmup 0.08、weight decay 0.01，alpha 为 rank 的两倍。",
        "- 参数：rank 8/16/32 × 学习率 5e-5/1e-4/2e-4 共 9 组，另测 dropout 0.10、有效 batch 8 和 32，共 12 组。",
        "- 每组 seed 42，训练 3 轮，保存并评测每轮；初筛前两组再用 seed 17、2026 复跑，共最多 16 次完整训练、48 个检查点。所有 cosine 日程按 3 轮设置，表中轮次指该日程下的检查点。",
        "- 推理：非思考、贪心、repetition_penalty 1.10、最大新输出 768 tokens、评测 batch 8，所有配置相同。","",
        "## 选优规则","",
        "先排除验证集有输出上限命中或四项格式不完整的检查点，再按固定综合分选择轮次：","",
        "```text\n综合分 = 0.10 × 格式完整率\n       + 0.25 × 西医诊断严格一致率\n       + 0.25 × 主兼证组合一致率\n       + 0.20 × "+("同名方/汤归一的方名一致率" if revised else "有参考方名病例的严格方名一致率")+"\n       + 0.20 × 显式药味 micro F1\n```","",
        ("本轮在已查看初筛验证结果后、测试前修订方名口径，将参考表中同名方/汤归一；权重、训练配置、解码和质量门槛不变。所有已生成轮次重新评分、选优，原严格协议及选择记录单独保留。此修订不是事前预注册。" if revised else "当前采用原严格评分，同名方/汤归一结果仅另列；评分修订尚未在本目录执行。"),"",
        "轮次同分取较早轮次，配置同分优先较低 rank，再按预先声明顺序。初筛前两组完成三随机种子后，以各自最佳合格检查点的平均验证综合分选择配置。交付固定 seed 42。任何测试结果产生前先写定最终选择。","",
        "## 12 组参数初筛","",
        f"下表每行是对应配置在 seed 42 下、按上述规则选中的验证集检查点。方名列采用同名方/汤归一口径，验证集分母为 {dev_formula_n} 条。","",
        "| 配置 | rank | 学习率 | dropout | 有效 batch | 轮次 | 验证综合分 | 西医 | 主兼证 | 方名 | 药味 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in selected_rows:
        c,s=row["config"],row["selected"]
        base=f"| {c['id']} | {c['rank']} | {c['lr']:g} | {c['dropout']:g} | {c['batch']*c['accum']} |"
        if s:
            m=s["metrics"]
            lines.append(base+f" {s['epoch']} | {s['score']:.4f} | {p(m['western_exact'])} | {p(m['syndrome_combination_exact'])} | {p(row['formula_alias']['accuracy'])} | {p(m['explicit_herb_micro_f1'])} |")
        else:
            lines.append(base+" — | 不合格 | — | — | — | — |")
    lines += ["","### 每轮验证记录","",
              "| 配置 | 轮次 | 综合分 | 西医 | 主兼证 | 药味 F1 | 输出上限命中 | 合格 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for run in screen:
        for s in run["candidates"]:
            m=s["metrics"]
            lines.append(f"| {run['config']['id']} | {s['epoch']} | {s['score']:.4f} | {p(m['western_exact'])} | {p(m['syndrome_combination_exact'])} | {p(m['explicit_herb_micro_f1'])} | {s['hit_token_limit_n']} | {'是' if s['eligible'] else '否'} |")
    lines += ["","## 前两组随机种子复跑","",
              "固定同一患者分组，只改变训练及数据加载随机性。三次结果的标准差是重复训练的波动，不是测试集置信区间。","",
              "| 配置 | seed 42 | seed 17 | seed 2026 | 平均验证综合分 | 样本标准差 |",
              "|---|---:|---:|---:|---:|---:|"]
    for entry in repeat:
        scores=[f"{r['selected']['score']:.4f}" if r['selected'] else "不合格" for r in entry["runs"]]
        lines.append("| "+entry["config"]["id"]+" | "+" | ".join(scores)+" | "+(f"{entry['mean_score']:.4f} | {entry['score_std']:.4f}" if entry['all_seeds_eligible'] else "不合格 | —")+" |")
    if final:
        s=final["selected"]
        lines += ["",f"最终选择 **{s['config']['id']}，seed 42，第 {s['selected']['epoch']} 轮**。该配置三随机种子平均验证综合分为 {final['selected_config_mean']:.4f}，样本标准差为 {final['config_score_std']:.4f}。","",
                  "## 历史固定测试集对照","",
                  "测试使用首轮相同的 107 条记录，属于已有测试集的复测；本轮只测试最终胜出模型和冻结的 v1 模型，不按测试分数重新选参数。指标衡量与原诊疗记录的一致性。","",
                  "| 指标 | 冻结 v1 | 本轮 v2 | 差值 |","|---|---:|---:|---:|"]
    if len(tests)==2:
        for label,key in [("西医诊断严格一致率","western_exact"),("主兼证组合一致率","syndrome_combination_exact"),
                          ("显式药味 micro F1","explicit_herb_micro_f1"),("药名剂量单位 micro F1","dose_pair_micro_f1"),
                          ("处方字符 LCS F1","prescription_character_lcs_f1"),("四项格式完整率","format_complete")]:
            a,b=[tests[v]["report"]["metrics"][key] for v in ["v1","v2"]]
            lines.append(f"| {label} | {p(a)} | {p(b)} | {(b-a)*100:+.1f} 个百分点 |")
        a,b=[tests[v]["formula_alias"]["accuracy"] for v in ["v1","v2"]]
        lines += [f"| 方名一致率（96 条，同名方/汤归一） | {p(a)} | {p(b)} | {(b-a)*100:+.1f} 个百分点 |","",
                  "药味 F1 与方名一致率分别衡量明确药材和选方名称；方名相同不代表加减、药味和剂量相同。药味与剂量评分不自动展开经验方。","",
                  "### 按患者分组的配对差异","",
                  "将同一患者分组中的 v1/v2 结果成对重采样，bootstrap 2000 次，种子 42。每次重新计算一致率和 micro F1，再求 v2−v1。下表为百分点差异的 95% 区间，逐项列示。","",
                  "| 指标 | 差值 | 95% 区间 |","|---|---:|---:|"]
        for key,label in [("western_exact","西医诊断"),("syndrome_combination_exact","主兼证组合"),
                          ("formula_alias_accuracy","方名归一一致率"),("explicit_herb_micro_f1","显式药味 micro F1"),
                          ("dose_pair_micro_f1","药名剂量单位 micro F1"),("prescription_character_lcs_f1","处方字符 LCS F1")]:
            d=differences[key];lo,hi=d["patient_group_bootstrap_95ci"]
            lines.append(f"| {label} | {d['difference']*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] |")
        lines += ["","### 分证型结果","",
                  "| 主兼证组合 | 测试数 | v1 匹配数 | v2 匹配数 | v2 一致率 |","|---|---:|---:|---:|---:|"]
        classes=tests["v1"]["report"]["metrics"]["syndrome_per_class"]
        for name,old in classes.items():
            new=tests["v2"]["report"]["metrics"]["syndrome_per_class"][name]
            lines.append(f"| {name} | {old['n']} | {old['correct']} | {new['correct']} | {p(new['accuracy'])} |")
    lines += ["","## 资源与过程文件","",
              "本轮只使用 GPU 0，其他 GPU 和其他用户进程未操作。原 v1 权重保留，v2 单独导出。","",
              "下表统计初筛 seed 42。耗时只含正式训练；峰值显存为 PyTorch 已分配量。生成评测、进程启动、权重导出时间另计。","",
              "| 配置 | 可训练参数（百万） | 训练秒数 | 峰值显存 GiB |",
              "|---|---:|---:|---:|"]
    for row in selected_rows:
        r=row["resources"]
        lines.append(f"| {row['config']['id']} | {r['trainable_parameters']/1e6:.2f} | {r['train_seconds']:.1f} | {r['peak_allocated_gib']:.2f} |")
    lines += ["",
              "- `protocol.json`：当前参数、选择规则和数据/源码哈希；评分修订时间与原因见 `revision.json`。",
              "- `strict-protocol.json`、`strict-selections/`：修订前的严格评分协议与选择记录（执行修订后生成）。",
              "- `runs/`、`logs/`：每组配置、训练日志、每轮检查点。",
              "- `validation/`、`selections/`：验证集逐例输出与检查点选择。",
              "- `screen.json`、`repeat.json`、`final_selection.json`：初筛、复跑和最终选择。",
              "- `test/v1/`、`test/v2/`：历史固定测试集逐例结果。",
              "- `delivery/`：最终适配器与合并 BF16 权重。","",
              "本轮保持数据内容不变，用于观察训练参数的影响。查体信息缺失、处方表达不统一和少数证型不足，仍需要下一版真实数据补齐。","",
              "![参数与验证表现](parameter_comparison.png)",""]
    (root/"多参数实验报告.md").write_text("\n".join(lines),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"]=FontProperties(fname=str(font)).get_name()
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    grid=np.full((3,3),np.nan)
    grid_text={(i,j):"未完成" for i in range(3) for j in range(3)}
    for row in selected_rows[:9]:
        c,s=row["config"],row["selected"]
        cell=([8,16,32].index(c["rank"]),[5e-5,1e-4,2e-4].index(c["lr"]))
        grid_text[cell]="不合格"
        if s:
            grid[cell]=s["score"]
    axes[0].imshow(grid,cmap="YlGnBu",vmin=.35,vmax=.65,aspect="auto")
    for i in range(3):
        for j in range(3):
            axes[0].text(j,i,f"{grid[i,j]:.3f}" if np.isfinite(grid[i,j]) else grid_text[i,j],ha="center",va="center")
    axes[0].set(xticks=range(3),xticklabels=["5e-5","1e-4","2e-4"],yticks=range(3),yticklabels=[8,16,32],
                xlabel="学习率",ylabel="LoRA rank",title="seed 42 最佳合格验证综合分")
    ranked=sorted([r for r in selected_rows if r["selected"]],key=lambda r:r["selected"]["score"])
    axes[1].barh([r["config"]["id"] for r in ranked],[r["selected"]["score"] for r in ranked],color="#178476")
    axes[1].set(xlabel="验证综合分",title=f"参数初筛（已完成 {len(screen)}/12 组）")
    axes[1].spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(root/"parameter_comparison.png",dpi=180)
    print(json.dumps({"screen_completed":len(screen),"repeat_configs":len(repeat),"test_versions":list(tests),
                      "selected":final["selected"]["config"] if final else None},ensure_ascii=False))


if __name__ == "__main__":
    main()
