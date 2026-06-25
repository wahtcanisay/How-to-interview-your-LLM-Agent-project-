# MiniMind 项目面试逐条过审清单

> 按 `LLM_Project_Interview_Framework.md` 框架，逐条落地的 MiniMind 版本。面试前 1 小时过一遍。

---

## 一、训练线

### 1. 模型

| 自问 | 回答 |
|------|------|
| 用了什么架构？ | Qwen3-0.6B 的 Decoder-Only：Pre-Norm + RMSNorm + GQA + SwiGLU + RoPE + QK-Norm |
| 为什么选 Qwen3 而非 LLaMA？ | Qwen3 生态兼容性好（可直接转 llama.cpp/vllm/ollama），且提供了完整的 chat_template 和 tool_call 范式 |
| 参数量怎么定的？ | 非均匀压缩：hidden 1024→768、layers 28→8、heads 16/8→8/4、vocab 151K→6.4K，得 64M |
| 为什么不是等比？ | MobileLLM 论文指出 d_model < 512 时窄维度退化严重，所以宽度保守（75%）、层数激进（28%）、词表极限（4.2%） |
| Dense vs MoE 怎么选的？ | 两个都做了。Dense 64M 快速复现，MoE 198M/A64M 探索专家路由在小模型上的可行性（4 experts / top-1） |

### 2. 数据

| 自问 | 回答 |
|------|------|
| Pretrain 数据从哪来？ | 匠数大模型数据集 + Magpie-Align 等公开源，经清洗去重后统一为 text→NTP 格式，量级 1.2GB(mini)/10GB(主线) |
| SFT 数据从哪来？ | 匠数 + Magpie-Align + R1-Distill-SFT + COIG + Step-3.5-Flash-SFT，量级 1.6GB/14GB |
| 有没有合成数据？ | 有：基于 Qwen3-4B 合成了约 10 万条 Tool Call 数据 + Qwen3 系列 reasoning 蒸馏数据 |
| 怎么确保数据有效性？ | 统一为多轮对话格式 + chat_template 校验；Tool Call 数据确保 tools/tool_calls/tool_response 链条完整 |
| DPO 数据怎么来的？ | 抽样自 DPO-En-Zh-20k（53MB），重组为 chosen/rejected 偏好对格式 |
| RL 数据怎么来的？ | 从 SFT 数据按长度和对话轮次筛选，最后一个 assistant 留空供 rollout，量级 24MB |
| Agent RL 数据？ | `agent_rl.jsonl`(86MB) + `agent_rl_math.jsonl`(18MB)，带 gt 最终校验目标 |

### 3. 算法

| 自问 | 回答 |
|------|------|
| Pretrain 用什么？ | Next-Token Prediction + CrossEntropy（pad=-100 ignore） |
| SFT 用什么？ | CE loss，仅对 assistant 区域计算（labels masking 滑动窗口定位 `<|im_start|>assistant` … `<|im_end|>`） |
| DPO 为什么选它？ | Off-policy，无需 Reward Model，显存低（只需 Actor + Ref），实现简单；适合偏好/安全对齐 |
| DPO 的局限？ | 不做在线探索，对智力能力提升有限（取决于偏好数据质量） |
| PPO 为什么还要做？ | On-policy 在线采样，适合探索式学习；PPO 是 RLHF 的经典基线 |
| PPO 的问题？ | 双网络耦合（Actor+Critic），Critic 初期估计不准会带偏 Actor，显存 1.5-2× |
| GRPO 相比 PPO 的优势？ | 去 Critic，组内标准化（μ/σ）替代 GAE，单网络更稳定；从训练曲线看 reward 上升更平稳 |
| GRPO 的坑？ | 退化组问题：64M 模型某题所有回答都差不多的差 → 组内标准差接近 0 → 学习信号消失 |
| CISPO 是什么？ | GRPO 的 loss 变体：ratio 被 clip 后梯度流被截断，CISPO 把 ratio 改为裁剪权重×logπ，保留梯度路径 |
| 为什么小模型用 model-based reward 而非 rule-based？ | 64M 模型在数学题上几乎所有回答都错误 → rule-based 二元 reward 全零 → 策略梯度消失。连续 RM 分数 (-2.5~+3.0) 即使都差也能区分细微差异 |

### 4. 资源

| 自问 | 回答 |
|------|------|
| 用什么卡？ | 单卡 NVIDIA 3090 24GB |
| 各阶段耗时？ | Pretrain ≈1.2h、SFT ≈1.1h、Tool Call ≈0.9h、RL ≈1.1h，总计约 4.3h（mini 数据） |
| 成本？ | 约 1.3¥/h × 4.3h ≈ 5.6 元人民币（mini 路线） |
| 显存怎么省？ | bfloat16 AMP + 梯度累积(accumulation=8) + LoRA 只训旁路参数 |
| 训练慢怎么办？ | torch.compile 加速、DDP 多卡、DeepSpeed；数据加载用 datasets 内存映射 + pin_memory |

### 5. 调优

| 自问 | 回答 |
|------|------|
| LR 为什么逐阶段递减？ | Pretrain 5e-4（从头学需大步长）→ SFT 1e-5（对齐已有知识）→ DPO 4e-8（极小幅调整防遗忘）→ GRPO 3e-7 |
| β(DPO) 为什么是 0.15？ | 平衡"学偏好信号"和"不过度偏离 Ref Model"；β 过小过拟合噪声，过大则太保守 |
| 怎么监控训练？ | wandb/swanlab 看 loss/logits_loss/aux_loss/reward/advantages_std/KL_ref |
| 断点续训怎么做？ | `lm_checkpoint()` 保存 model/optimizer/scaler/epoch/step/wandb_id，恢复时精确到 step 级 skip |
| 遇到过什么 badcase？ | Agentic RL 中多轮上下文错位（tool_response 拼接位置错误导致模型误读）；解决：严格按 chat_template 的角色顺序拼接 |

---

## 二、推理线

### 1. 输入

| 自问 | 回答 |
|------|------|
| 输入格式？ | chat_template Jinja 模板渲染，角色标记 `<|im_start|>role\n...<|im_end|>\n` |
| prompt engineering？ | open_thinking 动态开关：训练时混合空 `<think>` 和显式 reasoning_content → 推理时可选思考模式 |
| 为什么不同 prompt 有效果差异？ | 训练时概率性注入 system prompt 增强了推理鲁棒性；训练时移除了 80% 的空 think 标签使模型更倾向直答 |

### 2. 模型推理

| 自问 | 回答 |
|------|------|
| 怎么部署？ | PyTorch 原生 `generate()` / Streamlit WebUI / OpenAI API Server / vllm / ollama / llama.cpp |
| 推理加速？ | KV Cache + Flash Attention (sdpa) + bfloat16 |
| 采样策略？ | temperature=0.85, top_p=0.85, top_k=50, repetition_penalty=1.0 |

### 3. 输出

| 自问 | 回答 |
|------|------|
| 怎么评估？ | C-Eval、C-MMLU、OpenBookQA 等多基准评测 |
| 输出不行怎么兜底？ | Tool Call 场景有 JSON 解析失败检测 + 格式校验；对话场景有重复惩罚 + 长度范围限制 |

---

## 三、整体复盘

### STAR

| 维度 | 回答 |
|------|------|
| **S**ituation | 大模型训练对个人开发者门槛极高（数百B参数、千卡集群），想从零理解 LLM 全链路但现有框架（trl/peft）过度封装 |
| **T**ask | 从零用 PyTorch 实现一个 64M 微型 LLM，覆盖完整的 Pretrain→SFT→RL 训练链路，所有核心算法不依赖高层封装 |
| **A**ction | 参考 Qwen3-0.6B 架构压缩 → 从零实现所有模块 → 完成 8 个训练阶段 → 兼容主流推理生态 |
| **R**esult | 64M 模型可在单卡 3090 上 2h 内完成 Pretrain+SFT 全流程，成本约 3 元，支持 vllm/ollama/llama.cpp |

### 经典问题

**Q：遇到的最大困难？**

Agentic RL 中多轮 tool_call 的上下文拼接：模型生成 tool_call 后需要将 tool_response 拼回上下文，但拼错位置会导致模型误把 tool_response 当作自己的输出。解决方式：严格按 chat_template 定义的角色顺序（assistant→tool→assistant）拼接，并在每次拼接后校验 token 序列的合法性。

**Q：如果重新做？**

1. 层数选 12 而非 8：MobileLLM 结论倾向于深度，8 层在 64M 量级偏浅，12×640 可能是更好的"瘦高"配置
2. 预训练阶段加入更多代码数据：当前模型对代码理解较弱
3. RL 阶段尽早引入 rule-based reward 混合（如数学题答案匹配），而非纯依赖 RM 连续分数

**Q：如果要上生产？**

1. 安全对齐：目前只做了 DPO 偏好对齐，没有做 red-teaming 和 safety RLHF
2. 幻觉检测：没有 RAG 检索增强或 factuality reward
3. 并发推理：当前 generate() 是单 batch，需要 vllm 的 continuous batching
4. 长文本：虽有 YaRN 外推，但训练时 max_seq_len 仅 340~768，实际长文本效果未知
