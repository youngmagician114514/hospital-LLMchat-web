# 颈椎病结构化模型训练与评测

训练输入是去除姓名的病例文本，输出为西医诊断、主证、兼证、方药四项。项目病例没有辨证理由或推理过程标签，因此本轮使用非思考模式，不生成推理训练样本。

## 文件用途

- `prepare_data.py`：纠正列含义、去重、去除姓名、按患者及相同输入分组划分数据，并提取 Word 中的 16 首经验方。
- `train.py`：BF16 LoRA SFT，只对回答部分计算损失，逐轮保存检查点。
- `evaluate.py`：生成回答、解析四项结果，计算与原始记录的一致性和患者分组 bootstrap 区间。
- `run_training.py`：两步试跑后进行正式训练，记录退出状态和超时。
- `select_and_package.py`：在验证集上选择检查点，再运行独立测试，导出 LoRA 和合并权重。
- `infer.py`：从文本文件执行单例推理。
- `serve.py`：提供普通响应和 SSE 的 OpenAI 兼容接口，以及独立方剂参考查询。

## 数据处理

原表 1080 条，删除 2 条完整重复记录后保留 1078 条。训练集 867 条，验证集 104 条，测试集 107 条。患者按姓名分组；同名可能涉及不同患者，仍保守分在同一集合。相同的去姓名输入也归入同组。分组划分的种子为 42，不把患者姓名写入模型输入或服务器数据。

原表“舌、脉诊”列全为“颈椎病”，按实际内容解释为中医诊断；舌脉信息取自“中医四诊信息”。未知年龄保留缺失状态，不补年龄。原始 Excel 保持不变。

方剂参考来自《施杞教授临证经验方20230301(1).docx》。处方中的经验方名称、加减、原始剂量和炮制药名保留。未标单位的数字不自动改为克，方剂组成作为独立参考表，不用来虚构病例标签或推理过程。方剂查询返回原方组成和原处方文本，不自动完成有歧义的加减合并。

## 训练与模型选择

起点为官方后训练权重 Qwen3-8B，BF16 LoRA，rank 16，alpha 32，dropout 0.05，学习率 1e-4，3 轮，单卡 batch 4，梯度累积 4。训练最大长度 2048，超长直接报错，不截掉回答。使用 SDPA、梯度检查点和 cosine 学习率。

每轮检查点先在验证集生成回答。任务分数为：格式完整率 10%、西医诊断一致率 25%、主兼证组合一致率 25%、有明确方名记录上的方名一致率 20%、显式药味 micro F1 20%。同分取较早检查点。

初始验证发现重复处方生成，随后统一加入 `repetition_penalty=1.10`，重新比较三个检查点，并增加“验证集零输出长度上限命中”的交付条件。第 2 轮通过此条件，第 1、3 轮分别有 1、2 条到达上限，因此交付第 2 轮。早期自动控制器也执行过其他配置的测试；这些记录全部保留，其测试得分未用于修改解码参数或检查点选择。最终配置和原始模型采用相同解码参数重新评测，测试集不参与选择。

## 指标口径

诊断一致率与证型一致率比较记录标签，证型末尾的“型”不影响匹配。方名一致率只统计原处方明确包含参考方名的样本，并单独报告分母。显式药味 F1 只提取处方中明确写出的“药名＋数字”；药名与炮制名严格匹配，不将原方成分暗中加入两端。剂量匹配同时要求药名、数值、单位一致。字符 LCS F1 使用最长公共子序列，不等于临床合理性评分。

置信区间采用患者分组 bootstrap，2000 次，种子 42。当前测试集仅 107 条，部分证型样本很少。指标衡量与原始诊疗记录的一致性，未开展独立医生盲评或临床结局验证。仅含颈椎病病例，不能据此判断其他疾病、病例识别或通用问诊能力。

## 在训练服务器启动推理

```bash
cd /workspace/lwb/tcm-sft
CUDA_VISIBLE_DEVICES=0 env/bin/python scripts/serve.py \
  --model delivery/qwen3-8b-tcm-v1-bf16 \
  --reference delivery/formulas.json \
  --host 127.0.0.1 --port 18080
```

接口为 `/v1/models`、`/v1/chat/completions`、`/reference/formulas`、`/reference/lookup`。`stream:true` 返回 SSE。服务默认单请求串行生成，限制输入加输出不超过 4096 tokens。它适用于这次模型验收和小规模使用；较高并发可使用 vLLM 加载相同合并权重。

另一个终端中请求流式输出：

```bash
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b-tcm-v1","messages":[{"role":"user","content":"病例：患者男，40岁。颈痛1年伴左上肢麻木1周，左侧椎间孔挤压试验阳性，霍夫曼征阴性。舌暗，苔薄，脉弦。"}],"stream":true,"max_tokens":512}'
```

生成使用非思考、贪心解码、`repetition_penalty=1.10`，默认最大新 tokens 为 768。合并权重中的 generation config 也保存了重复惩罚参数。

单卡 3090 的 BF16 权重约 16.4 GB，实际部署还需留出 KV cache 与运行时显存；本轮 H100 上的推理结果不能替代 3090 性能实测。vLLM 请求应设置 `chat_template_kwargs: {"enable_thinking": false}`，并使用本目录 `common.py` 中的 system prompt。

原网站继续使用现有 API。本轮不将诊断专用 SFT 模型自动替换到病例识别、问诊助手或独立问诊中。

## API 对照评测

`evaluate_api.py` 在同一测试集上比较原提示、七条训练示例、七示例加本地证型及 16 首方剂参考三种条件。测试答案不进入请求；关闭思考，temperature 0，最大输出 768 tokens，共享并发上限 3。每次输出、用量、耗时和错误都保存，支持从已有输出继续。

推荐 Python 3.11 或更高版本。可以通过 `CPA_BASE_URL` 与 `CPA_API_KEY` 环境变量提供接口，密钥不进入参数、协议和日志。未提供环境变量时，可读取本机 Codex provider 配置中的对应凭据；不修改该配置。

```bash
python scripts/evaluate_api.py --data data --out results/cpa-ecnu-max
```

`make_api_report.py` 根据保存的原始输出生成 CPA 与本地 SFT 的比较报告。底层模型版本以接口能验证的返回信息为准，用户给出的版本名称另行记录。

开启低强度思考的补充测试使用独立输出目录，避免覆盖关闭思考的协议和结果：

```bash
python scripts/evaluate_api.py --data data --out results/cpa-ecnu-max/thinking \
  --profiles clinic --thinking low
```

该组保留相同的七示例和本地参考提示，开启低强度思考，总输出上限 4096 tokens，使用上游默认采样参数。只保存思考文本的长度和 token 用量，不保存思考正文。

## 多参数 SFT 实验（v2）

`sweep.py` 以 12 组预先声明的配置比较学习率、LoRA rank、dropout 和有效 batch，每组训练 3 轮并保存全部轮次。初筛 seed 42，前两组再以 seed 17、2026 复跑。所有训练、生成评测和导出串行使用物理 GPU 0，子进程固定 `CUDA_VISIBLE_DEVICES=0`；控制器不会启动其他 GPU 上的任务。

验证集先要求零输出上限命中及四项格式全部完整，再按本页的固定综合分选择轮次。最终比较前两组的三种子平均验证分，交付固定 seed 42。写定最终选择后，才评测胜出模型与冻结的 v1 模型。107 条测试记录沿用首轮，报告为历史固定测试集复测，不作为新的独立外部验证。

实验目录为 `/workspace/lwb/tcm-sft/experiments/sweep-v2-20261130/`。`protocol.json` 保存数据、源码哈希和选择规则；`status.json` 保存当前进度；`selections/`、`validation/` 保留逐轮结果。`controller.lock` 防止同一实验重复运行；恢复时核验协议一致性，训练目录不完整时明确报错，不自动混合结果。

```bash
python3 scripts/sweep.py \
  --out /workspace/lwb/tcm-sft/experiments/sweep-v2-20261130 \
  --data /workspace/lwb/tcm-sft/data \
  --model /yuanc/Models/Qwen3-8B \
  --python /workspace/lwb/tcm-sft/env/bin/python \
  --expected-data-hashes expected_data_hashes.json \
  --reference-adapter /workspace/lwb/tcm-sft/delivery/qwen3-8b-tcm-v1-adapter
```

`train.py` 新增可配置的 `--dropout` 和 `--lora-alpha`；默认仍为 0.05 和 rank 的两倍，保持 v1 设置。`snapshot_sweep.py` 归档日志、协议和逐例结果，不包含模型张量；最终适配器另外备份。本机使用 `make_sweep_report.py --root <过程目录> --data <冻结数据目录>` 生成对比报告及图表。

`serve.py --model-id qwen3-8b-tcm-v2` 可为新权重指定接口模型名，默认仍为 v1。`verify_delivery.py` 支持指定模型、实验目录和端口，临时验收服务只使用 GPU 0，完成后退出。

### v2 方名评分修订

检查初筛验证结果后发现，原严格评分区分同名“方/汤”。本轮在测试前将该项改为 `common.formula_reference_name` 的同名后缀归一结果，综合分权重和其他条件不变。验证集可识别方名分母由严格口径的 81 条变为归一口径的 91 条。此修订发生于查看验证结果之后，与原方案一起报告。

`review_alias_scores.py --root <过程目录> --data <数据目录> --out <预览JSON>` 可只读重算所有已生成轮次，不启动 GPU，也不替换原选择记录。

恢复实验时，先确认旧训练子进程已结束，再停止原控制器；将原 `protocol.json`、`selections/`、`screen.json` 等选择记录分别保存到 `strict-*`，保留训练和验证输出。`revision.json` 记录原协议 SHA256、修订原因和时间，并明确 `after_screen_validation_seen: true`、`before_any_v2_test: true`。然后以 `sweep_alias.py` 替换启动命令中的 `sweep.py`，复用既有权重和生成结果，重新选择全部轮次，再确定复跑对象。

修订控制器检查冻结数据身份，保留原 `metrics.json`，另写 `metrics_alias.json`；其源码及共享评分源码哈希记入当前协议。未归档的严格选择记录会阻止启动。当前是否已在服务器执行，以实验目录的 `revision.json` 和 `status.json` 为准。

`revise_sweep.py` 可检查已暂停的原控制器、已结束的子进程、冻结源码以及测试未开始状态；默认只展示计划，`--apply` 才归档原选择记录并启动修订控制器。`audit_sweep.py --root <完整过程目录> --data <冻结数据目录>` 在交付后校验数据、全部轮次评分、复跑选择、最终选择与测试顺序、普通及 SSE 验收结果；它只在 CPU 上读取记录。
