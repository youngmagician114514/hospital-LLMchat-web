"""Add model cards, base license, startup script and a delivery manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from common import SYSTEM_PROMPT


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--base",required=True)
    ap.add_argument("--python",required=True)
    args=ap.parse_args();root=Path(args.root);base=Path(args.base)
    read=lambda p:json.loads(Path(p).read_text(encoding="utf-8"))
    assert read(root/"status.json")["stage"]=="completed"
    choice=read(root/"final_selection.json");run=choice["selected"];cfg=run["config"]
    test=read(root/"test/v2/metrics.json");m=test["metrics"]
    delivery=root/"delivery";adapter=delivery/"qwen3-8b-tcm-v2-adapter";merged=delivery/"qwen3-8b-tcm-v2-bf16"
    provenance=read(root/"base_weight_provenance.json")
    assert provenance["all_weights_match_official"]
    adapter_config=read(adapter/"adapter_config.json")
    adapter_config["base_model_name_or_path"]=provenance["repo"]
    adapter_config["revision"]=provenance["official_revision"]
    (adapter/"adapter_config.json").write_text(json.dumps(adapter_config,ensure_ascii=False,indent=2),encoding="utf-8")
    contract={"base_model":provenance["repo"],"base_revision":provenance["official_revision"],
              "system_prompt":SYSTEM_PROMPT,"enable_thinking":False,"do_sample":False,
              "repetition_penalty":1.10,"max_new_tokens":768,
              "evaluated_torch":"2.10.0+cu128","evaluated_transformers":"4.57.3","evaluated_peft":"0.18.0"}
    (adapter/"inference_contract.json").write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding="utf-8")
    shutil.copy2(delivery/"formulas.json",adapter/"formulas.json")
    example='''"""Run the adapter with its frozen inference contract on GPU0."""
import argparse
import json
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel

root=Path(__file__).resolve().parent
contract=json.loads((root/"inference_contract.json").read_text(encoding="utf-8"))
ap=argparse.ArgumentParser()
ap.add_argument("--base",default=contract["base_model"])
ap.add_argument("--case-file",type=Path)
ap.add_argument("--offline",action="store_true")
args=ap.parse_args()
case=args.case_file.read_text(encoding="utf-8") if args.case_file else "患者男，40岁，颈痛1年伴左上肢麻木1周。颈部活动受限，左侧椎间孔挤压试验阳性，霍夫曼征阴性。舌暗，苔薄，脉弦。"
options={"revision":contract["base_revision"],"local_files_only":args.offline}
tokenizer=AutoTokenizer.from_pretrained(args.base,**options)
model=AutoModelForCausalLM.from_pretrained(args.base,torch_dtype=torch.bfloat16,attn_implementation="sdpa",**options).to("cuda")
model=PeftModel.from_pretrained(model,root).merge_and_unload().eval()
prompt=tokenizer.apply_chat_template([{"role":"system","content":contract["system_prompt"]},{"role":"user","content":"病例：\\n"+case}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
inputs=tokenizer(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
if inputs.input_ids.shape[1]+contract["max_new_tokens"]>4096:
    raise ValueError("Input plus output exceeds 4096 tokens")
with torch.inference_mode():
    output=model.generate(**inputs,do_sample=False,repetition_penalty=contract["repetition_penalty"],max_new_tokens=contract["max_new_tokens"],pad_token_id=tokenizer.eos_token_id,eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True))
'''
    compile(example,"example_inference.py","exec")
    (adapter/"example_inference.py").write_text(example,encoding="utf-8")
    for folder,kind in [(adapter,"LoRA 适配器，配合官方 Qwen3-8B 加载"),(merged,"合并 BF16 权重，可独立加载")]:
        for name in ["LICENSE","NOTICE"]:
            if (base/name).exists():shutil.copy2(base/name,folder/name)
        text=f'''---
base_model: Qwen/Qwen3-8B
library_name: transformers
license: apache-2.0
language:
- zh
tags:
- peft
- lora
---

# qwen3-8b-tcm-v2

{kind}。

根据颈椎病病例生成西医诊断、主证、兼证和方药四项。输入提示使用项目 `common.py` 中的 system prompt，聊天模板设置 `enable_thinking=False`。

训练数据为 867 条去姓名病例，验证 104 条，历史固定测试 107 条。rank {cfg['rank']}，alpha {cfg['rank']*2}，学习率 {cfg['lr']:g}，dropout {cfg['dropout']:g}，有效 batch {cfg['batch']*cfg['accum']}。三轮 cosine 日程中选中 seed 42、第 {run['selected']['epoch']} 轮检查点。

配置按三种子平均验证综合分选择，平均 {choice['selected_config_mean']:.4f}，样本标准差 {choice['config_score_std']:.4f}。测试不用于重新选择配置。

方名评分在已查看初筛验证结果后、测试前修订为同名方/汤后缀归一，其他权重与条件不变。原严格结果和修订记录保留在实验目录。

历史固定测试集：西医诊断记录一致率 {m['western_exact']*100:.1f}%，主兼证组合一致率 {m['syndrome_combination_exact']*100:.1f}%，显式药味 micro F1 {m['explicit_herb_micro_f1']*100:.1f}%，药名剂量单位 micro F1 {m['dose_pair_micro_f1']*100:.1f}%。完整结果及方名归一指标见实验报告。

推理使用非思考、贪心、repetition_penalty=1.10、max_new_tokens=768。模型监督目标为四项最终答案。16 首经验方组成另外保存在 `formulas.json`，作为查询资料。

训练和接口验收硬件为 H100 80GB，使用物理 GPU 0。病例原始资料与逐例结果不包含在模型权重包中。

基座 revision：`{provenance['official_revision']}`。适配器包附带 `inference_contract.json` 和 `example_inference.py`，包含完整提示和生成参数。在训练服务器离线运行：

```bash
python example_inference.py --base /yuanc/Models/Qwen3-8B --offline
```

可用 `--case-file 病例.txt` 读取 UTF-8 文本。其他机器可省略 `--base` 以加载上述官方版本。评测环境：torch 2.10.0+cu128、transformers 4.57.3、peft 0.18.0。
'''
        if folder == merged:
            text=text[:text.index("适配器包附带")]+"合并权重使用项目启动脚本或 vLLM 加载，完整推理设置同实验报告。\n"
        (folder/"README.md").write_text(text,encoding="utf-8")
    launcher='''#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec PYTHON_PLACEHOLDER "$ROOT/scripts/serve.py" \
  --model "$ROOT/delivery/qwen3-8b-tcm-v2-bf16" \
  --model-id qwen3-8b-tcm-v2 \
  --reference "$ROOT/delivery/formulas.json" \
  --host 127.0.0.1 --port "${PORT:-18080}"
'''
    import shlex
    (delivery/"start_inference.sh").write_bytes(launcher.replace("PYTHON_PLACEHOLDER",shlex.quote(args.python)).encode())
    (delivery/"start_inference.sh").chmod(0o700)
    (delivery/"README.md").write_text(f'''# SFT v2 模型交付

配置：{cfg['id']}，rank {cfg['rank']}，学习率 {cfg['lr']:g}，dropout {cfg['dropout']:g}，有效 batch {cfg['batch']*cfg['accum']}，seed 42，第 {run['selected']['epoch']} 轮。

## 启动

```bash
bash {delivery}/start_inference.sh
```

默认只使用 GPU 0，监听 127.0.0.1:18080。可用 `PORT=18180 bash .../start_inference.sh` 改端口。模型名为 `qwen3-8b-tcm-v2`，支持 `/v1/models`、`/v1/chat/completions`、SSE 和独立方剂查询。

`qwen3-8b-tcm-v2-bf16/` 为独立合并权重；`qwen3-8b-tcm-v2-adapter/` 为 LoRA 适配器，需要官方 Qwen3-8B。原 v1 目录保留。数据、参数和结果见上级实验目录。
''',encoding="utf-8")
    archive=delivery/(adapter.name+".tar.gz")
    with tarfile.open(archive,"w:gz") as tar:tar.add(adapter,arcname=adapter.name)
    files=[]
    for p in sorted(delivery.rglob("*")):
        if p.is_file() and p.name not in {"manifest.json","export.json"}:
            files.append({"path":str(p.relative_to(delivery)),"bytes":p.stat().st_size,"sha256":sha(p)})
    (delivery/"manifest.json").write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding="utf-8")
    # Refresh the export inventory after adding model cards and licenses.
    export=read(delivery/"export.json")
    export["files"]=[r for r in files if r["path"].startswith((adapter.name+"/",merged.name+"/"))]
    export["post_packaged"]=True
    (delivery/"export.json").write_text(json.dumps(export,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"adapter_archive":str(archive),"bytes":archive.stat().st_size,"sha256":sha(archive)},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
