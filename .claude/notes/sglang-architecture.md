# SGLang 推理框架架构总览（学习用）

> 写给从零学 LLM 推理框架的人。所有 `file:line` 都是仓库里真实位置。
> 配合对话讲解，不是百科全书——遇到不懂的名词到第 9 节"术语表"查。

---

## 0. 一张图：进程拓扑与请求旅程

```
                     ┌────────────────────────────────────────┐
   HTTP Client ─────▶│  进程 1: HTTP Server                   │
   (OpenAI API)      │    └ TokenizerManager (协程在里面)       │
                     │  python/sglang/srt/entrypoints/         │
                     │    http_server.py  +  engine.py        │
                     └──────────────┬─────────────────────────┘
                                    │ ZMQ 消息（io_struct.py 定义）
                                    │ 文本已转成 token id
                                    ▼
            ┌──────────────────────────────────────────────────┐
            │  进程 2: Scheduler (× TP 数量)                     │
            │    主循环 event_loop_normal / event_loop_overlap   │
            │  ├ waiting_queue / running_batch                  │
            │  ├ 组 batch → 调 ModelRunner → 处理结果              │
            │  ├ 持有：模型权重、KV pool、RadixCache、attn backend │
            │  └ python/sglang/srt/managers/scheduler.py         │
            └──────────────┬───────────────────────────────────┘
                           │ ZMQ：每步生成的 token id + meta
                           ▼
            ┌─────────────────────────────────────┐
            │  进程 3: DetokenizerManager           │
            │    token id → 文本片段（流式）         │
            │    detokenizer_manager.py            │
            └──────────────┬──────────────────────┘
                           │ ZMQ：文本回送
                           ▼
                  HTTP Client (流式响应)
```

**为什么是多进程而不是多线程**：Python GIL + Scheduler 的 GPU 调用是阻塞的，多线程会让 HTTP 服务卡死。多进程之间用 **ZMQ**（一个轻量级消息队列库）通信，消息体格式集中定义在 `managers/io_struct.py`。

**一次请求的完整时间线**：

```
1. HTTP POST /v1/chat/completions 进 FastAPI handler          (~ms)
2. TokenizerManager: 文本 → token id；分配 rid，记账             (~ms)
3. ZMQ send → Scheduler 收到 Req                                (μs)
4. Scheduler.waiting_queue 入队
5. Scheduler 主循环 N 轮：
   - 第 k 轮: 组进 prefill batch (EXTEND)，跑 forward，得首 token
   - 第 k+1..k+m 轮：纯 decode 或 MIXED，每轮吐 1 token
   - 流式: 每吐一个 token 就 ZMQ 推给 DetokenizerManager
6. DetokenizerManager: token id → 文本片段 → ZMQ 回推
7. TokenizerManager: 通过 asyncio 队列推给 FastAPI 响应流
8. 客户端收到 SSE chunk
9. Scheduler 检测到 EOS / max_new_tokens → 释放 KV cache → 流结束
```

---

## 1. 顶层目录地图

仓库根目录关键位置：

```
sglang-dev/
├── python/sglang/               # ★ 主要 Python 包
│   ├── srt/                    # ★★ "SGLang Runtime"——推理服务器全部代码在这
│   ├── launch_server.py        # CLI 入口：python -m sglang.launch_server
│   ├── bench_serving.py        # benchmark 客户端
│   └── bench_one_batch.py      # 单 batch 性能测试
├── sgl-kernel/                  # AOT 编译的高性能 CUDA/C++ 算子
├── sgl-router/                  # Rust 写的 router（前置负载均衡 / PD 路由）
├── test/                        # 测试
├── docs/                        # 文档
└── benchmark/                   # 各类 benchmark 脚本
```

**重点：`python/sglang/srt/` 是所有 runtime 代码的根**。下表是它的子目录全景：

| 子目录 | 一句话职责 | 学习优先级 |
|---|---|---|
| `entrypoints/` | 进程入口 + 编排（HTTP server、Engine SDK、gRPC） | ★★★ 必读 |
| `managers/` | 控制平面：Tokenizer / Scheduler / Detokenizer 三个进程 | ★★★ 必读 |
| `model_executor/` | 执行器：调模型 forward、CUDA Graph | ★★★ 必读 |
| `mem_cache/` | KV cache 管理：RadixCache、memory pool、HiCache 分层 | ★★★ 必读 |
| `layers/` | 算子层：attention 多后端、MoE、量化、采样、LayerNorm | ★★ 看个别 |
| `models/` | 各模型定义（Llama、Qwen、DeepSeek 等几十个） | ★ 用到再翻 |
| `speculative/` | 推测解码：EAGLE、ngram、MTP | ★★ 看一下骨架 |
| `disaggregation/` | PD 分离：prefill 和 decode 跑在不同节点 | ★★ 后期看 |
| `distributed/` | TP/PP/EP 通信、分布式 init | ★★ 看接口 |
| `sampling/` | 采样器（temperature、top-k、top-p、惩罚） | ★ 接口 |
| `constrained/` | JSON/正则/grammar 约束输出（xgrammar、outlines） | ★ 接口 |
| `lora/` | LoRA 多适配器加载与切换 | ★ 用到再看 |
| `moe/` | MoE（Mixture of Experts）专家路由 | ★ 用到再看 |
| `quantization/` | FP8 / FP4 / INT4 / GPTQ / AWQ 等量化 | ★ 用到再看 |
| `eplb/` | EP load balancing：MoE 专家在多卡间动态再平衡 | ★ 后期看 |
| `configs/` | 模型配置类（ModelConfig 等） | ★ 数据结构参考 |
| `connector/` | 远程权重源（S3、HuggingFace、SafeTensors） | ★ |
| `multimodal/` | 多模态（图像、视频）输入处理 | ★ 用到再看 |
| `session/` | 多轮会话管理 | ★ |
| `eplb/`、`elastic_ep/` | 弹性专家并行 | ★ |
| `tokenizer/` | 自定义 tokenizer 工具 | ★ |
| `grpc/` | gRPC server（替代 HTTP） | ★ |

> 还有 `dllm/`（扩散 LLM）、`hardware_backend/`、`ray/`、`weight_sync/`、`compilation/`、`platforms/` 等更专门的目录。先忽略。

---

## 2. 控制平面三大主角

### 2.1 TokenizerManager —— 前端、文本入口

**职责**：
- 接 HTTP 请求（FastAPI handler 调它的方法）
- 跑 tokenizer：文本 → token id
- 分配请求 ID（rid）
- 通过 ZMQ 把 `TokenizedGenerateReqInput` 推给 Scheduler
- 异步等结果回流，推给 HTTP 响应

**位置**：`python/sglang/srt/managers/tokenizer_manager.py`

**关键类**：`TokenizerManager`

**为什么是单独的进程/协程**：tokenizer 是 CPU 密集（尤其是 multimodal 图像预处理），不能阻塞 GPU 进程；同时它是请求的"会计"，要维护"哪些 rid 还在跑"、要支持 abort/cancel。

**关键交互**：
- ← HTTP layer (`http_server.py`)
- → Scheduler（ZMQ）
- ← DetokenizerManager（ZMQ，回流结果）

### 2.2 Scheduler —— 整个 runtime 的心脏

**职责**：
- 持有模型权重（通过 ModelRunner）
- 持有 KV cache pool + RadixCache
- 持有 attention backend
- 主循环：收请求 → 组 batch → 跑 forward → 处理结果

**位置**：`python/sglang/srt/managers/scheduler.py:286` class `Scheduler`

**核心方法**：
- `event_loop_normal` (`:1429`)：标准主循环
- `event_loop_overlap` (`:1456`)：CPU 调度与 GPU 计算重叠（默认开启）
- `get_next_batch_to_run` (`:2422`)：决定下一步 batch
- `run_batch` (`:2989`)：调 ModelRunner forward
- `process_batch_result` (`:3194`)：处理输出、出 EOS、更新 KV 引用计数

**核心状态**：
- `waiting_queue: List[Req]` (`:899`)：等开始 prefill 的请求
- `running_batch: ScheduleBatch` (`:901`)：正在 decode 的请求
- `cur_batch` / `last_batch` (`:903/:905`)：当前/上一个 batch
- `chunked_req` (`:935`)：当前正在 chunked prefill 的请求（如果有）

**TP 视角**：N 个 TP rank 各起一个 Scheduler 进程。所有 Scheduler 之间通过 NCCL 同步前向，但调度决策可以是"主从"（rank 0 做决策，其他 rank 跟随）也可以"全员决策"（每个 rank 独立做同样的决策——靠输入一致保证一致结果）。

### 2.3 DetokenizerManager —— 后端、文本出口

**职责**：
- 接 Scheduler 推过来的 token id
- 跑 tokenizer.decode：token id → 文本片段
- 处理流式拼接（防止 BPE 把一个汉字拆两半）
- ZMQ 回推给 TokenizerManager

**位置**：`python/sglang/srt/managers/detokenizer_manager.py`

**为什么独立进程**：detokenize 也是 CPU 活，独立出去不卡 scheduler。

### 2.4 Engine —— 编排器

**位置**：`python/sglang/srt/entrypoints/engine.py`

**职责**：
- 解析 server_args
- `mp.Process` spawn 三个核心进程
- 设置 ZMQ 通信
- 提供 Python SDK 接口（`Engine.generate()` 之类，供用户直接调，不用走 HTTP）

**对应 `Engine` 类**：实现了 `EngineBase` 接口，HTTP server 和 Python SDK 都用它。

---

## 3. 数据平面：模型怎么跑

### 3.1 ModelRunner —— 持有模型，执行一次 forward

**位置**：`python/sglang/srt/model_executor/model_runner.py:341` class `ModelRunner`

**职责**：
- 加载模型权重（调 `model_loader/`）
- 初始化 KV pool（`MHATokenToKVPool` / `MLATokenToKVPool`）
- 初始化 attention backend（FlashInfer / FlashAttention / Triton / TRTLLM 等）
- 提供 `forward(forward_batch)`：跑一次前向
- 管理 CUDA Graph 捕获 / replay

**核心交互**：
- ← Scheduler.run_batch 调它
- → 模型类（`models/llama.py` 等）
- → KV pool、RadixCache、attention backend

### 3.2 CUDA Graph Runner —— 把 decode 步骤"录下来"

**位置**：`model_executor/cuda_graph_runner.py`

**为什么**：纯 decode 步每次形状基本固定（batch_size × 1 token），CUDA kernel launch 开销占比可观。把 decode 一步"录"成 CUDA Graph，每次 replay 跳过 launch 开销。

**变体**：
- `breakable_cuda_graph_runner.py`：支持中途打断
- `piecewise_cuda_graph_runner.py`：分段 capture（更灵活）
- `eagle_draft_cuda_graph_runner.py`：speculative 的 draft 模型也用 graph

### 3.3 ForwardBatch —— 单次 forward 的"传单"

**位置**：`model_executor/forward_batch_info.py:282` class `ForwardBatch`

把"这一次 forward 需要的所有信息"打包成一个对象：
- 哪些 token、属于哪些 req
- KV cache 索引（每个 token 该读/写 KV pool 的哪个位置）
- forward_mode（EXTEND / DECODE / MIXED / IDLE）
- attention metadata（cu_seqlens、page table 等，由 attention backend 准备）
- sampling 信息

模型层、attention backend、采样器都从 `ForwardBatch` 取自己要的字段。这是数据平面最重要的"接口对象"。

`ForwardMode` 枚举（`:83`）值：

| 值 | 含义 |
|---|---|
| `EXTEND` | prefill（包括首次 prefill 和 chunked 续接） |
| `DECODE` | 纯 decode |
| `MIXED` | 同一 batch 里既有 EXTEND 也有 DECODE |
| `IDLE` | 这一步该 rank 没事做（DP 不均时出现） |
| `SPLIT_PREFILL` | 长 prompt 切片 prefill |
| `DRAFT_EXTEND` / `DRAFT_EXTEND_V2` | speculative 的 draft 模型 prefill |
| `DLLM_EXTEND` | 扩散 LLM 模式 |

### 3.4 模型类 —— `models/llama.py` 之类

**位置**：`python/sglang/srt/models/`

每个模型一个文件（`llama.py`、`qwen3.py`、`deepseek_v2.py` …）。每个文件定义 `XxxForCausalLM` 类，组合 `XxxModel`（堆叠的 layer）和 `lm_head`。

层里调用：
- `layers/radix_attention.py` 的 `RadixAttention` 做注意力
- `layers/linear.py` 的各种 Linear（带 TP 切分）
- `layers/layernorm.py` 的 RMSNorm
- `layers/rotary_embedding/` 的 RoPE
- `layers/moe/` 的 MoE（如果是 MoE 模型）

模型自己不管 KV cache 怎么存——它只调 `RadixAttention(q, k, v, forward_batch)`，由 attention backend 去查 forward_batch 里的 KV 索引、读写 KV pool。

### 3.5 Attention Backend —— 算 attention 的可插拔后端

**位置**：`python/sglang/srt/layers/attention/`

为什么有这么多后端：
- 不同硬件（H100 / A100 / AMD MI300 / Intel）支持不同算子
- 不同模型架构（MHA vs MLA）需要不同实现
- 不同精度需要不同 kernel

主要后端：

| 后端 | 文件 | 用途 |
|---|---|---|
| FlashInfer | `flashinfer_backend.py` | 默认 MHA/GQA 后端，最成熟 |
| FlashInfer MLA | `flashinfer_mla_backend.py` | MLA 后端（DeepSeek） |
| FlashAttention3 | `flashattention_backend.py` | H100 高性能 |
| Triton | `triton_backend.py` | Triton 实现，可移植性好 |
| TRT-LLM MHA / MLA | `trtllm_mha_backend.py` / `trtllm_mla_backend.py` | TensorRT-LLM 算子 |
| FlashMLA | `flashmla_backend.py` | DeepSeek 团队的 MLA 算子 |
| CutlassMLA | `cutlass_mla_backend.py` | Cutlass MLA |
| AiTER | `aiter_backend.py` | AMD 平台 |
| Torch Native | `torch_native_backend.py` | 调 PyTorch 原生（debug 用） |

注册表：`attention_registry.py`。CLI 通过 `--attention-backend` 选。

每个 backend 实现统一接口（继承 `base_attn_backend.py`）：
- `init_forward_metadata(forward_batch)`：从 forward_batch 提取 attention 所需的 meta
- `forward_extend(...)` / `forward_decode(...)`：实际 attention 算子

### 3.6 RadixAttention —— 模型里调的 attention 模块

**位置**：`python/sglang/srt/layers/radix_attention.py:54` class `RadixAttention`

不要被名字迷惑——它是一个 `nn.Module`，模型代码里在每一层用它代替 `nn.MultiheadAttention`。它内部：
1. 把 Q/K/V 交给当前 forward 的 attention backend
2. attention backend 查 forward_batch.req_to_token_pool 找 KV 索引
3. 读 KV pool 里历史 K/V、写新 K/V
4. 返回 attention 输出

"Radix" 来自 `RadixCache`——但这个名字主要表明"这个 attention 模块和 RadixCache 体系协同"，本身不是 radix tree 算法。

---

## 4. KV Cache 子系统（mem_cache）

这一节最重要。SGLang 在这层做了核心差异化。

### 4.1 三层结构

```
┌──────────────────────────────────────────────────┐
│ 4.3 RadixCache  ── 前缀树索引，按 token 找已有 KV  │  ◀── prefix sharing 入口
└─────────────────────┬────────────────────────────┘
                      │ "请求 i 第 j 个 token 在哪？"
                      ▼
┌──────────────────────────────────────────────────┐
│ 4.2 ReqToTokenPool  ── 二维表 [req_id, token_pos] │
│                    → 在 KV pool 的物理槽位          │
└─────────────────────┬────────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────────┐
│ 4.1 KVCache (MHATokenToKVPool / MLATokenToKVPool) │  ◀── 真正的 K/V 数据
│     一大块显存，按 token 切槽位                      │
└──────────────────────────────────────────────────┘
```

**通俗版**：
- `KVCache` = 大显存池（"硬盘"）
- `ReqToTokenPool` = 索引表（"文件系统的 inode"）
- `RadixCache` = 前缀查找树（"基于内容找重复块的 dedup 索引"）

### 4.2 KVCache（底层池）

**位置**：`python/sglang/srt/mem_cache/memory_pool.py`

主要类：
- `KVCache` (`:809`) 抽象基类
- `MHATokenToKVPool` (`:905`)：标准 MHA / GQA。形状 `[num_layers, num_slots, num_kv_heads, head_dim]`
- `MLATokenToKVPool` (`:1743`)：DeepSeek 的 MLA，K/V 用压缩表示
- `MHATokenToKVPoolFP4` (`:1375`)：FP4 量化版
- `HybridLinearKVPool` (`:1517`)：混合线性注意力（Mamba 等）
- `DSATokenToKVPool` (`:2119`)：DeepSeek DSA（DeepSeek Sparse Attention）

**核心 API**：
- `set_kv_buffer(layer, loc, k, v)`：把 (k, v) 写入指定槽位
- `get_kv_buffer(layer)`：拿到整层的 KV buffer（attention backend 用）
- `alloc(num_tokens)`：分配 num_tokens 个空闲槽位
- `free(loc)`：释放槽位

**显存视角**：启动时一次性分配一大块（按 `--mem-fraction-static` 算），运行中不再 cudaMalloc。

### 4.3 ReqToTokenPool（索引层）

**位置**：`mem_cache/memory_pool.py:138` class `ReqToTokenPool`

二维表：
```python
req_to_token: torch.Tensor  # shape (max_running_requests, max_context_len)
# req_to_token[r, i] = 第 r 个 req 的第 i 个 token 在 KVCache 里的物理位置
```

**为什么需要这层**：
- KVCache 是按 token 切的扁平池，物理上不连续分配（被 RadixCache 管的是逻辑层）
- attention kernel 需要快速知道"req r 第 i 个 token 该读哪里"
- 把这个映射 batch 化、向量化（一个 tensor），kernel 一次性拿到 → 高效

### 4.4 RadixCache（前缀复用层）

**位置**：`python/sglang/srt/mem_cache/radix_cache.py:261` class `RadixCache`

**这是 SGLang 的招牌**。一棵 radix tree（基数树/压缩前缀树），节点是 `TreeNode`（`:198`），每个节点上存一段 token 序列对应的 KV cache 槽位区间。

```
                    root
                   /    \
       [system prompt]  [其他]
            /                \
       [user A 后续]      [user B 后续]
```

新请求来时：
1. 在 tree 上 match 它的 token 序列，找最长公共前缀
2. 命中的部分：**直接复用已有 KV cache**，跳过这段的 prefill
3. 没命中的部分：正常 prefill，并把新算出来的 KV append 到 tree

LRU 驱逐：当 KV pool 满了，从 tree 上引用计数为 0 的叶子向上回收。

**变体**：
- `radix_cache_cpp.py`：C++ 实现版（性能更高）
- `swa_radix_cache.py`：sliding window attention 适配
- `mamba_radix_cache.py`：Mamba 模型适配
- `hiradix_cache.py`：HiCache 分层版本（结合 GPU/CPU/SSD 多级存储）

### 4.5 HiCache（分层 KV 存储）

**位置**：`mem_cache/hicache_storage.py`、`hiradix_cache.py`、`memory_pool_host.py`

把 KV cache 扩展到 GPU 显存之外：
- L0：GPU HBM（最快）
- L1：CPU DRAM（容量大，带宽慢一点）
- L2：本地 SSD / 远程对象存储（最大，最慢）

冷的前缀被赶下层，需要时拉回来。对长 system prompt、多轮 agent 场景非常友好。

---

## 5. 并行与分布式（distributed）

### 5.1 几种并行

| 名称 | 全称 | 切的是什么 | 通信瓶颈 |
|---|---|---|---|
| TP | Tensor Parallel | 把每层权重切到多卡 | 每层 1-2 次 all-reduce |
| PP | Pipeline Parallel | 把层数切给多卡（不同层在不同卡） | stage 之间一次 P2P |
| DP | Data Parallel | 不同请求分给不同卡（多副本） | 极少 |
| EP | Expert Parallel | MoE 的不同 expert 分给不同卡 | all-to-all |
| DP attention | Data Parallel attention | 注意力部分 DP、FFN 部分 TP | 各自不同 |

SGLang 支持所有这些组合。

### 5.2 关键位置

- `python/sglang/srt/distributed/parallel_state.py`：初始化各种 group（TP group、PP group、EP group）
- `distributed/communication_op.py`：封装常用通信原语
- `layers/communicator.py`、`layers/communicator_dsa_cp.py`：模型层里的通信调用点
- `layers/dp_attention.py`：DP attention 实现

### 5.3 EPLB（Expert Parallel Load Balancing）

**位置**：`python/sglang/srt/eplb/`

MoE 模型里不同 expert 的负载不均（有的热门、有的冷门），会让某些卡空转。EPLB 动态统计每个 expert 的活跃度，定期重新分配。

---

## 6. 高级特性

### 6.1 Speculative Decoding（推测解码）

**位置**：`python/sglang/srt/speculative/`

**思路**：用一个小模型（draft model）一次生成多个候选 token，主模型一次 forward 验证它们。验证通过的 token 直接吐出，不通过的丢弃。**用闲着的算力换吞吐**——非常适合 decode 这种 memory-bound 的场景。

**主要方法**：
- **EAGLE / EAGLE-V2**：训练专门的 draft 头（`eagle_worker.py`, `eagle_info.py`）
- **MTP (Multi-Token Prediction)**：DeepSeek-V3 自带的多 token 预测头（`frozen_kv_mtp_worker.py`）
- **n-gram**：用历史输出做简单的 n-gram 预测（`ngram_worker.py`）
- **Standalone**：完全独立的小模型当 draft（`standalone_worker.py`）

调度入口：Scheduler 启动时根据 `--speculative-algorithm` 选 worker。

### 6.2 Disaggregation（PD 分离）

**位置**：`python/sglang/srt/disaggregation/`

**思路**：prefill（计算密集）和 decode（访存密集）有完全不同的硬件需求。把它们部署在不同的 GPU 节点上，prefill 节点算完 KV cache 后传给 decode 节点。

- `prefill.py`：prefill 节点的 Scheduler mixin
- `decode.py`：decode 节点的 Scheduler mixin
- `mooncake/` / `nixl/` / `mori/`：不同的 KV 传输后端

### 6.3 LoRA

**位置**：`python/sglang/srt/lora/`

支持同时加载多个 LoRA adapter，请求时用 `lora_id` 字段指定用哪个。`lora_overlap_loader.py` 实现"边算边换 adapter"。

### 6.4 量化

**位置**：`python/sglang/srt/layers/quantization/`

FP8 (W8A8 / W8A16)、FP4、INT8、INT4 (GPTQ / AWQ)、ModelOpt、QServe 等。模型加载时由 `quantization/__init__.py` 选择。

### 6.5 Constrained Decoding（结构化输出）

**位置**：`python/sglang/srt/constrained/`

强制输出符合某种 schema（JSON、正则、CFG）。后端：xgrammar（默认）、outlines、llguidance。在 logits 上做手脚——不合法的 token 加 -inf。

`grammar_manager.py` 管 grammar 编译缓存。

---

## 7. 关键数据结构速查

| 结构 | 位置 | 用途 |
|---|---|---|
| `Req` | `managers/schedule_batch.py:642` | 一个请求的完整状态：token、采样参数、KV 索引、未完成的 chunked 块 |
| `ScheduleBatch` | `managers/schedule_batch.py:1491` | scheduler 攒出来的一组 Req + 公共信息（forward_mode、attention meta） |
| `ForwardBatch` | `model_executor/forward_batch_info.py:282` | 单次 forward 的"传单"，给模型层和 attention backend 用 |
| `ForwardMode` | `model_executor/forward_batch_info.py:83` | EXTEND/DECODE/MIXED/IDLE 等枚举 |
| `RadixCache` | `mem_cache/radix_cache.py:261` | 前缀复用主索引 |
| `TreeNode` | `mem_cache/radix_cache.py:198` | RadixCache 的节点 |
| `RadixKey` | `mem_cache/radix_cache.py:56` | tree 上比较用的 key（含 lora_id 等区分维度） |
| `MHATokenToKVPool` | `mem_cache/memory_pool.py:905` | 标准 MHA/GQA 的 KV 池 |
| `MLATokenToKVPool` | `mem_cache/memory_pool.py:1743` | DeepSeek MLA 的 KV 池 |
| `ReqToTokenPool` | `mem_cache/memory_pool.py:138` | req → token 物理位置的索引表 |
| `RadixAttention` | `layers/radix_attention.py:54` | 模型层调用的 attention nn.Module |
| `Scheduler` | `managers/scheduler.py:286` | 主调度器 |
| `TokenizerManager` | `managers/tokenizer_manager.py` | 前端 |
| `ModelRunner` | `model_executor/model_runner.py:341` | 持有模型、执行 forward |
| `Engine` | `entrypoints/engine.py` | 进程编排器、Python SDK |
| `ServerArgs` | `srt/server_args.py` | 所有 CLI 参数集中地 |
| `io_struct` 各类 | `managers/io_struct.py` | ZMQ 消息体 |

---

## 8. 阅读源码推荐路径

我们后面就按这个顺序细看：

1. **看 Scheduler 主循环**（已开始）
   - `scheduler.py:1429` `event_loop_normal`
   - `:2422` `get_next_batch_to_run`
   - `:2989` `run_batch`
   - `:3194` `process_batch_result`

2. **看 schedule_batch 的 Req / ScheduleBatch**
   - 一个请求长什么样
   - 怎么从 waiting → running
   - prefill 完了怎么 merge 进 running_batch

3. **看 KV cache 三层**
   - `MHATokenToKVPool`（最简单的池）
   - `ReqToTokenPool`（索引表）
   - `RadixCache`（前缀树）
   - 一次 prefill / decode 怎么穿过这三层

4. **看 ModelRunner.forward**
   - 入参 `ForwardBatch` 是怎么组装的
   - 怎么走到 attention backend
   - CUDA Graph 的 capture / replay

5. **看一个具体 attention backend**
   - 推荐 `flashinfer_backend.py`（默认、最成熟）
   - extend / decode 两个路径
   - cu_seqlens / page_table 是怎么组的

6. **看一个模型类**
   - 推荐 `models/llama.py`（最简单）
   - 怎么用 `RadixAttention`、`RMSNorm`、`RoPE`、`Linear`
   - TP 切分长什么样

7. **进阶**：speculative / disaggregation / EPLB / HiCache 任选

---

## 9. 术语表（按主题分类）

### 9.1 LLM 模型层基础

| 术语 | 含义 |
|---|---|
| **token** | 词表里的一个最小单元（字、词、子词），用整数 id 表示 |
| **vocab_size** | 词表大小（Llama-3：128,256） |
| **embedding** | 把 token id 映射成向量。lookup table，形状 `(vocab_size, hidden_size)` |
| **hidden state** | 每个 token 在某一层的向量表示，形状 `(seq, hidden_size)`。是 Transformer 的"主干道" |
| **hidden_size / d_model / dim** | hidden state 的维度。Llama-3-70B 是 8192 |
| **residual stream** | hidden state 这条"贯穿所有层的中央总线"。每个子模块只能"读取-计算-加回" |
| **logits** | 模型最后一层线性投影到词表后的"原始分数"，形状 `(vocab_size,)`，softmax 之前 |
| **lm_head** | hidden_size → vocab_size 的投影矩阵 |
| **layer / block** | Transformer 的一层，包含 attention 子层 + FFN 子层 + 残差 + norm |
| **head** | 多头注意力的"头"。Q/K/V 沿 dim 维度切成多段并行做 attention |
| **head_dim** | 每个头的维度。常见 64/128 |
| **num_attention_heads** | Q 的头数 |
| **num_kv_heads** | K/V 的头数。MHA 时 = Q 头数；GQA 时更少；MQA 时 = 1 |
| **MHA** | Multi-Head Attention，Q/K/V 头数相同 |
| **GQA** | Grouped Query Attention，K/V 头数少于 Q，多个 Q 头共享一组 K/V |
| **MQA** | Multi-Query Attention，K/V 各只有 1 头 |
| **MLA** | Multi-head Latent Attention（DeepSeek），用低秩压缩 KV |
| **Q / K / V** | Query / Key / Value，注意力的三个角色 |
| **W_Q / W_K / W_V / W_O** | 注意力四个投影矩阵 |
| **causal mask** | 自回归约束：位置 i 不能看到 j > i。softmax 前给非法位置加 `-inf` |
| **softmax 的 √d 缩放** | scores 除以 √head_dim，避免分布过尖导致梯度消失 |
| **FFN / MLP** | Feed-Forward Network，每个 token 独立做的两层 MLP（含 SwiGLU 等激活） |
| **RMSNorm / LayerNorm** | 标准化，让分布稳定。Llama/Qwen 用 RMSNorm（比 LayerNorm 更便宜） |
| **pre-norm / post-norm** | norm 放在子层之前还是之后。现代 LLM 都用 pre-norm |
| **RoPE** | Rotary Position Embedding，旋转位置编码。把位置信息以"旋转"的方式注入 Q、K |
| **SwiGLU** | FFN 里常用的激活函数（替代 GELU） |
| **KV cache** | 缓存每层每 token 的 K、V 张量，避免重算 |
| **prefill / extend** | 第一次处理 prompt 或追加一段 token，多个 token 并行算 |
| **decode** | 自回归生成阶段，每步算 1 个 token |
| **TTFT** | Time To First Token，首 token 时延 |
| **TPOT / ITL** | Time Per Output Token / Inter-Token Latency，每个生成 token 的间隔 |

### 9.2 推理框架 / 调度

| 术语 | 含义 |
|---|---|
| **Continuous Batching / Iteration-level Scheduling** | 每跑完一步 forward 重新决定下一步 batch，请求随时进出 |
| **static batching** | 朴素的"凑齐再跑、一起结束"模式，已被淘汰 |
| **HoL blocking** | Head-of-Line blocking，队头慢请求堵住后面的人 |
| **prefill batch / extend batch** | 当前步是 prefill |
| **decode batch / running batch** | 当前步是 decode |
| **MIXED** | 同一步既有 prefill 又有 decode |
| **chunked prefill** | 把长 prompt 切块，每步只 prefill 一小块 |
| **chunked_prefill_size** | 上一项的块大小 CLI 参数 |
| **overlap scheduling** | CPU 调度和 GPU 计算时间上重叠（默认开） |
| **CUDA Graph** | 把一组 CUDA kernel launch 录成图，减少 launch 开销 |
| **req / Req** | 一个请求的内部表示对象 |
| **rid** | request id，标识一个请求 |
| **waiting_queue** | 等开始 prefill 的请求 |
| **running_batch** | 正在 decode 的请求 |

### 9.3 KV Cache / 内存

| 术语 | 含义 |
|---|---|
| **KV pool** | 一大块预分配的显存，按 token 切槽位存 K、V |
| **PagedAttention** | vLLM 的方案：把 KV 切成定长 block 间接寻址（像虚拟内存分页） |
| **block / page** | KV pool 切的小块 |
| **page_size / block_size** | 每块多少 token |
| **prefix caching / prefix sharing** | 多请求共享公共 prompt 前缀的 KV |
| **RadixCache** | SGLang 的前缀树索引，做全局前缀复用 |
| **TreeNode** | RadixCache 节点 |
| **HiCache** | KV 分层存储（GPU → CPU → SSD） |
| **eviction / LRU** | KV 显存满时按某策略淘汰 |
| **lock ref / inc_lock_ref / dec_lock_ref** | RadixCache 节点的引用计数，正在用的不能淘汰 |

### 9.4 注意力实现

| 术语 | 含义 |
|---|---|
| **FlashAttention** | 高效 attention 内核，sram 友好 |
| **FlashInfer** | 另一家高性能 attention 库，对 paged KV / variable length 友好 |
| **varlen attention** | 一个 batch 里多个序列长度不同，用 `cu_seqlens` 拼接 |
| **cu_seqlens** | cumulative sequence lengths，告诉 kernel 每段的边界 |
| **page table** | paged attention 里"逻辑 block id → 物理 block id"的映射 |

### 9.5 分布式与并行

| 术语 | 含义 |
|---|---|
| **TP** | Tensor Parallel，每层权重切多卡 |
| **PP** | Pipeline Parallel，层切多卡 |
| **DP** | Data Parallel，多副本 |
| **EP** | Expert Parallel（MoE），不同 expert 在不同卡 |
| **DP attention** | 注意力 DP、FFN TP 的混合方案 |
| **all-reduce / all-gather / reduce-scatter / all-to-all** | 集合通信原语 |
| **NCCL** | NVIDIA 集合通信库 |
| **EPLB** | Expert Parallel Load Balancing，专家动态重平衡 |

### 9.6 高级特性

| 术语 | 含义 |
|---|---|
| **speculative decoding** | 小模型生成多 token，大模型验证 |
| **EAGLE** | 一种 speculative 方法 |
| **MTP** | Multi-Token Prediction（DeepSeek） |
| **draft model** | speculative 里的小模型 |
| **acceptance rate** | speculative 中 draft 被主模型接受的比例 |
| **PD disaggregation** | prefill 和 decode 跑不同节点 |
| **LoRA** | Low-Rank Adapter，小参数的微调 |
| **MoE** | Mixture of Experts，多个 FFN 专家路由 |
| **router** | MoE 决定 token 走哪个 expert 的网络 |
| **expert** | MoE 里每一个独立的 FFN |
| **constrained decoding** | 强制输出符合 JSON/正则/grammar |
| **xgrammar / outlines** | 常用的 constrained decoding 后端 |
| **quantization** | 权重/激活降精度（FP8、INT4、…）省显存提带宽 |

### 9.7 通信 / 进程

| 术语 | 含义 |
|---|---|
| **ZMQ / ZeroMQ** | 进程间消息队列库，SGLang 三大进程间通信 |
| **io_struct** | ZMQ 消息体定义所在 |
| **mp.Process** | Python 多进程的进程对象 |
| **TokenizerManager / Scheduler / DetokenizerManager** | 三大主进程 |

---

## 10. 一些常踩的迷思

1. **"prefill 就是 PREFILL，decode 就是 DECODE"——错**。SGLang 里 prefill 阶段在代码中叫 `ForwardMode.EXTEND`，因为同一路径也处理"chunked 续接"和"RadixCache 命中后只 extend 没命中的部分"。
2. **"RadixAttention 是一个 attention 算法"——错**。它只是 SGLang 模型代码里调用的 attention 模块名字，真正算 attention 的是后端（FlashInfer 等）。前缀复用逻辑在 `RadixCache`，不在 `RadixAttention`。
3. **"KV cache 存 hidden state"——错**。KV cache 存的是每层、每 token 的 K 和 V 张量，不是 hidden state 也不是 token id。
4. **"continuous batching = 大 batch"——错**。continuous batching 是"每步可换"，和 batch 多大正交。
5. **"MIXED mode 只是性能优化"——一半对**。它确实是性能优化，但更本质的是 SGLang 把 prefill 和 decode 解耦成"两种 forward kind 可以拼"——chunked prefill 离开 MIXED 就没法平滑工作。
6. **"Scheduler 进程就一个"——错**。每个 TP rank 一个 Scheduler 进程，它们之间通过 NCCL 同步。

---

## 11. CLI 参数到模块的快速对应

| 参数 | 控制什么 | 影响哪些文件 |
|---|---|---|
| `--model-path` | 模型路径 | `model_loader/`、`models/` |
| `--tp-size` | TP 并行度 | `distributed/`、各 Scheduler |
| `--dp-size` | DP 副本数 | `managers/data_parallel_controller.py` |
| `--mem-fraction-static` | 静态预留显存比例 | `MHATokenToKVPool` 启动分配 |
| `--max-running-requests` | 同时 decode 上限 | `ReqToTokenPool` 的第一维 |
| `--max-total-tokens` | KV pool 总槽位 | `MHATokenToKVPool` 第二维 |
| `--chunked-prefill-size` | chunked prefill 块大小 | `schedule_policy.py` |
| `--attention-backend` | 选 attention 后端 | `layers/attention/attention_registry.py` |
| `--enable-mixed-chunk` | 允许 MIXED forward mode | `scheduler.py` 决策分支 |
| `--enable-cache-report` | 报告 RadixCache 命中 | `mem_cache/` 统计 |
| `--speculative-algorithm` | 选 speculative 方法 | `speculative/spec_registry.py` |
| `--disaggregation-mode` | PD 分离模式 | `disaggregation/` |
| `--enable-hierarchical-cache` | 开 HiCache | `mem_cache/hiradix_cache.py` |

完整参数在 `server_args.py`。

---

## 后续：边讲边补充

这份文档是"骨架地图"，不是教程。每一节我们对话讲解时，会针对你提问的具体点细化某一块。

下一步：回到 **Layer 2 第二节** 的尾巴——KV cache 内部怎么管。我已经埋了两个思考题给你（朴素显存分配方案 / system prompt 复用），讲到第 4 节细节时正好接上你的思考。
