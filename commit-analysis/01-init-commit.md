# slime 第一个 commit 代码详解

> commit: `e0be9a0` — `init`  
> 对应位置: `HEAD~1183`（共 1183 个 commit）  
> 时间: 2025 年 4 月（Qwen3 发布时期）

---

## 背景

这不是"从零开始"的 commit。`init` 是把内部已经验证过的框架整理后**整体打包开源**，第一版 README 就写好了完整的架构介绍和快速上手文档。

---

## 一、入口：`train.py`（只有 60 行）

```python
def train(args):
    pgs = create_placement_groups(args)           # 分配 GPU 资源
    actor_model = create_actor_group(args, ...)   # 创建训练进程组（Megatron）
    rollout_generator = create_rollout_group(...) # 创建推理进程组（SGLang）

    ray.get(actor_model.async_init(...))           # 初始化、加载 ckpt
    ray.get(actor_model.async_init_weight_update_connections(rollout_generator))
    # ↑ 建立 Megatron → SGLang 的参数同步通道

    ray.get(actor_model.async_update_weights())   # 第一步先把 Megatron 参数同步给 SGLang

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        ray.get(rollout_generator.async_generate(rollout_id))  # 1. 推理生成数据
        ray.get(actor_model.async_train(rollout_id))           # 2. Megatron 训练
        ray.get(actor_model.async_update_weights())            # 3. 同步新参数给 SGLang
```

**整个 RL 训练循环只有三步：生成 → 训练 → 同步权重，反复循环。**

注意：`ray.get()` 是同步等待，第一版是**完全串行**的。没有 async pipeline，实现最简单，但 GPU 利用率不高（推理时训练侧 GPU 空闲，反之亦然）。后续版本才引入异步流水线。

---

## 二、数据流核心：`Sample` 类（`slime/utils/types.py`，20 行）

```python
@dataclass
class Sample:
    index: int            # 全局唯一编号，用于排序
    prompt: str           # 输入 prompt
    label: str            # ground truth（用于算 reward）
    response: str         # 模型生成的回复（文本）
    tokens: list[int]     # tokenized 的完整序列（prompt + response）
    response_length: int  # response 部分的 token 数
    truncated: bool       # 是否被截断（超过 max_length）
    reward: float         # 最终得分，由 reward model 算出来
    loss_mask: list[int]  # 哪些 token 参与 loss 计算
    metadata: dict        # 自定义字段，比如 raw_reward
    version: int          # 版本号，用于 off-policy 过滤
    aborted: bool         # 是否中途被放弃
```

**`Sample` 是整个系统的一等公民**：

- SGLang 推理后 → 填入 `tokens`、`response`、`truncated`
- reward model 算完后 → 填入 `reward`（及 `metadata["raw_reward"]`）
- Megatron 训练时 → 读取 `tokens`、`response_length`、`reward`、`loss_mask`

---

## 三、中间层：`Buffer`（`slime/ray/buffer.py`，Ray remote actor）

Buffer 是一个独立的 Ray Actor（独立进程），**不占 GPU，只占 CPU**，是训练和推理之间的解耦桥梁。

### a. 管理数据集

```python
# 从 jsonl 文件按顺序取 prompt
prompt_samples = self.dataset.samples[self.sample_offset : self.sample_offset + num_prompts]

# 每个 prompt 复制 n_samples_per_prompt 份
# GRPO 需要同一 prompt 多次采样才能算 advantage
for prompt_sample in prompt_samples:
    for _ in range(self.args.n_samples_per_prompt):
        sample = copy.deepcopy(prompt_sample)
```

### b. 过滤数据

```python
self.buffer_filter = load_function(self.args.buffer_filter_path)
```

用一个可自定义的函数决定 buffer 里哪些数据拿去训练。默认策略是 `pop_first`——直接拿最新的一批，旧数据丢弃。

### c. 数据格式转换

```python
def convert_samples_to_train_data(samples):
    return {
        "tokens": [...],           # token 序列
        "response_lengths": [...], # 每条回复长度
        "rewards": [...],          # reward 值
        "truncated": [...],        # 是否截断
        "loss_masks": [...],       # loss mask（可选，有时用于 tool call 等场景）
    }
```

把 `Sample` 对象列表转成 Megatron 能直接 consume 的字典格式。

---

## 四、推理侧：`RolloutRayActor`（`slime/ray/rollout.py`）

```python
@ray.remote
class RolloutRayActor(RayActor):
    def init(self, ...):
        self.infer_engine = SglangEngine(...)  # 包装了一个 SGLang HTTP server

    # 训练侧调用这两个接口之一来更新权重
    def update_weight_from_distributed(self, names, dtypes, shapes, group_name):
        # 通过 NCCL 分布式通信传参数（训推分离模式，GPU 不共享）
        return self.infer_engine.update_weight_from_distributed(...)

    def update_weight_from_cuda_ipc(self, ipc_handles):
        # 通过 CUDA IPC 共享显存句柄（colocate 模式，同一张 GPU 上）
        return self.infer_engine.update_weight_from_cuda_ipc(...)

    # 生命周期管理（colocate 模式下用于让出 GPU）
    def sleep(self, level=1):      # offload 到 CPU，释放 GPU 给 Megatron 训练
        self.infer_engine.sleep(level=level)
    def wake_up(self):             # 重新加载到 GPU，准备下一轮推理
        self.infer_engine.wake_up()
    def pause_generation(self):    # 权重更新期间暂停推理
    def continue_generation(self)  # 权重更新完毕，恢复推理
```

**权重更新的两条路径（第一版就都有了）：**

| 模式 | 方法 | 适用场景 |
|------|------|----------|
| 训推分离 | `update_weight_from_distributed` via NCCL | 训练和推理在不同 GPU 上 |
| colocate | `update_weight_from_cuda_ipc` via CUDA IPC | 训练和推理在同一批 GPU 上，用 IPC 传 handle 避免数据拷贝 |

---

## 五、整体数据流

```
jsonl 文件
    ↓
Buffer.get_samples()          → [Sample(prompt, label), ...]
    ↓  (每 prompt × n_samples_per_prompt 份)
SGLang 推理（HTTP server）
    ↓
Sample.tokens / response / truncated 被填满
    ↓
reward model 计算
    ↓
Sample.reward 被填满
    ↓
Buffer.convert_samples_to_train_data()
    ↓
{tokens, response_lengths, rewards, loss_masks, ...}
    ↓
Megatron 训练（GRPO loss = clipped policy gradient）
    ↓
新参数 via NCCL（分离）或 CUDA IPC（colocate）
    ↓
SGLang 权重更新（pause → update → continue）
    ↓
下一轮 rollout
```

---

## 六、第一版的关键设计决策

| 决策 | 内容 | 意义 |
|------|------|------|
| `Sample` 是一等公民 | 所有数据流通过统一 dataclass 传递 | Buffer 成为真正解耦的中间层 |
| 权重更新是主动推送 | Megatron 训完主动 push 给 SGLang | 而不是 SGLang 来 poll，避免不一致 |
| 两种权重更新路径 | NCCL / CUDA IPC 从第一版就都有 | 为不同部署拓扑做好了准备 |
| `sleep/wake_up` offload 机制 | SGLang 让出 GPU 给 Megatron | colocate 模式的核心，同一批 GPU 既训练又推理 |
| 完全串行（`ray.get()`） | 推理 → 等待 → 训练 → 等待 → 同步 | 实现最简单，GPU 利用率低，后续版本改为流水线 |

---

## 七、初始技术选型（与其他框架对比）

| | **slime** | veRL | OpenRLHF |
|--|-----------|------|----------|
| 训练引擎 | Megatron-LM | Megatron/FSDP | DeepSpeed/FSDP |
| 推理引擎 | SGLang（打 patch）| vLLM | vLLM |
| 调度框架 | Ray | Ray | 自研/Ray |
| 训推关系 | 完全解耦，Ray 独立进程 | 半解耦 | 解耦 |
| 目标规模 | MoE 超大模型 | 通用 | 通用 |

> **为什么选 SGLang 而不是 vLLM？**  
> 第一版 README 就说明了：*"We are collaborating with the SGLang community to merge the updates in sglang.patch into the main branch."*  
> 他们给 SGLang 打了 patch 扩展了 weight update 接口，并且选择和 SGLang 社区合作把这个能力合入主线，而不是自己维护 fork。

---

*下一篇：commit #2（HEAD~1182）— `update doc and fix empty loss mask bug`*
