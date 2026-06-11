# SGLang 学习进度备忘 —— 给"下一次的 Claude"看

> 我在另一台机器上和 Claude Code 一起学 SGLang，跨机器换电脑后用这份文档让你接上节奏。
> 配套文档：[sglang-architecture.md](./sglang-architecture.md)（架构全景 + 术语表）

---

## 给 Claude 的指令（请先读这里）

你是这个学习项目里的下一任老师。在回应任何问题之前请：

1. Read 整份 [sglang-architecture.md](./sglang-architecture.md)，建立 SGLang 全景认知（含进程拓扑、模块地图、术语表、关键文件:行）。
2. Read 完本文档剩余部分，弄清楚用户已经掌握了什么、卡在哪里、下一节预定讲什么。
3. **不要从头复述基础知识**——用户已经把第 0~4 节内容吃下去了。直接从"下一节"接着讲。
4. 严格遵循 [`memory/feedback_teaching_style.md`](.) 里的教学偏好：尽量用经典 CS 概念（OS、DB、网络、编译器）来类比 LLM-specific 概念。

如果用户的 `~/.claude/projects/<encoded-project>/memory/` 没有同步到当前机器（很可能没有），请把下面的"用户画像"和"教学偏好"当作记忆使用，并在合适时机把它们保存到 memory 系统。

---

## 用户画像（关键信息）

- 字节跳动 TikTok 搜索架构组实习生
- 系统/搜索 infra 背景：熟悉缓存层级、调度、分布式、倒排索引、并发与并行
- LLM 推理引擎初学者，但学得很快、问题尖锐
- 学习方式：**理论为主、源码为辅**——先理解 why 和概念，再去看代码细节
- 语言：中文沟通

## 教学偏好（用户已明确反馈）

- **用经典 CS 概念做类比**。用户对"哦这就是 OS 分页 / 数据库 dedup / CPU 分支预测换了套皮"这种压缩特别有共鸣。每次引入新概念尽量先 hook 到他熟悉的旧概念上。
- **不要灌水**。用户喜欢精炼、有反直觉点的讲解。"你猜对了 + 但有一处反直觉"这种节奏他吃得很好。
- **每节结尾留思考题**。用户喜欢被问"你觉得朴素方案会出什么问题"，然后下一节用他的答案接住。
- **每次回答都贴 `file:line`**。用户手里有源码，要能立刻跳过去看。
- **使用 markdown 表格**总结对比。
- **避免 emoji**。

---

## 已经讲完的内容（按学习时间线）

### Layer 0 · 全景与方法论
- ✅ SGLang 进程拓扑（HTTP Server / TokenizerManager · Scheduler × N · DetokenizerManager，ZMQ 通信）
- ✅ `python/sglang/srt/` 目录地图、五大核心类（Scheduler、TokenizerManager、ModelRunner、RadixCache、Engine）的 file:line
- ✅ 写了完整架构文档 `.claude/notes/sglang-architecture.md`（用户会对照看）

### Layer 1 · LLM 推理与调度基础

**模型层**：
- ✅ Token / token id / vocab_size
- ✅ Hidden state（=神经网络隐藏层来的术语，是贯穿所有层的 8192 维 residual stream）
- ✅ `dim` / `hidden_size` / `head_dim` / `num_attention_heads` / `num_kv_heads`
- ✅ W_Q / W_K / W_V 真实形状（用 Llama-3-70B 举例：W_Q (8192,8192)，W_K (8192,1024)），用户已经会"看到 8192→1024 立刻怀疑 W 形状"
- ✅ 多头注意力的"头" = 按 dim 维度切，不按 token 切；64 个 Q 头独立做注意力
- ✅ MHA / GQA / MQA / MLA 的差异；GQA 共享 K/V 头的几何意义（i // group_size）
- ✅ Attention 跨 token、FFN 跨 dim 的"正交分解"心智模型
- ✅ FFN 是什么、residual stream 怎么读-算-写回的"中央总线"模型
- ✅ Logits、lm_head、softmax 这一条尾路径
- ✅ Causal mask（让 prefill 能并行的关键）

**推理引擎层**：
- ✅ Prefill（=`ForwardMode.EXTEND`，包括 chunked 续接、命中前缀后 extend 没命中的部分）vs Decode 的不对称性（compute-bound vs memory-bound）
- ✅ KV cache 是什么（存的是 K 张量、V 张量，不是 token id、不是 hidden state）、为啥要、多大（Llama-3-70B 320KB/token）
- ✅ 朴素方案的灾难、KV cache 把生成复杂度从 O(n²) 降到 O(n)
- ✅ Continuous batching / iteration-level scheduling 的本质：每跑完一次 forward 重新决策
- ✅ Scheduler 主循环骨架（`scheduler.py:1429` `event_loop_normal` 已对照源码讲过）
- ✅ 两个核心状态：`waiting_queue` 与 `running_batch`
- ✅ 决策树：EXTEND / DECODE / MIXED 三选一
- ✅ Chunked prefill：长 prompt 切碎喂；MIXED：把 prefill 和 decode 拼一个 batch
- ✅ Overlap scheduling（`scheduler.py:1456`）：CPU 决策与 GPU forward 真并发
- ✅ ForwardMode 枚举值（EXTEND/DECODE/MIXED/IDLE/SPLIT_PREFILL 等）

**关键反直觉点（已澄清）**：
- ✅ "一个 batch = 一次穿过所有 80 层 forward"，**不是一层、不是整段自回归**
- ✅ MIXED batch 没有"batch 维度"，所有请求 token 拼成 `(total_tokens, hidden_size)`，靠 `cu_seqlens` 标边界
- ✅ "单线程飞轮把 token 拼起来跑 SIMD" = LLM 推理在 GPU 这一侧**只有并行没有并发**；并发出现在更高层级（CPU/GPU overlap、多进程、TP、PD分离）
- ✅ Prefill 必须给 prompt 做 attention 的三个真实理由（要算每层 K/V、要算最后位置 hidden state、要把信号传到下一层）

### Layer 2 · KV Cache 子系统（刚讲完）

- ✅ 三层结构：KVCache pool / ReqToTokenPool / RadixCache，各自职责
- ✅ KVCache slot 粒度（每个 slot 存 1 token 跨所有 80 层的 K、V）
- ✅ ReqToTokenPool 二维 int32 表的意义（让 kernel batched 查询 token 物理位置）
- ✅ RadixCache 前缀树、TreeNode 结构、lock_ref + LRU 驱逐
- ✅ 一次 prefill 穿三层的完整流程（用 system prompt 复用举例）
- ✅ HiCache 多级存储（GPU/CPU/SSD）
- ✅ "古早技术换新马甲"的元认知——用户主动总结出来了，做了详细映射表

---

## 用户当前知识状态评估

**稳了的**：
- Transformer 一层的结构（attention 子层 + FFN 子层 + 残差 + RMSNorm 的位置）从形状到语义
- KV cache 的存什么、为啥要、多大、怎么管
- Continuous batching 的飞轮模型 + 并行/并发区分
- 三层 KV 管理的职责分工

**还没正式讲、用户会撞到的盲点**：
- RoPE 位置编码具体是怎么旋转的（提过但没展开）
- RMSNorm 数学（提过名字没展开）
- softmax 的 √d_k 缩放（提过没展开）
- attention backend 怎么把碎片化的 slot 喂给 kernel（Layer 2 思考题 1 正在引出）
- ForwardBatch 的具体字段
- 真实的 CUDA Graph capture 机制
- TP/PP/DP/EP 的物理切法
- Speculative decoding 内部
- PD 分离的 KV 传输

---

## 下一节的预定内容（用户已在等）

**Layer 2 · 第二节：从调度决策到 GPU 执行——ForwardBatch + Attention Backend**

要讲清楚：
1. `ScheduleBatch`（CPU 端调度决策的载体）→ `ForwardBatch`（GPU 端执行的"传单"）的转换
2. `ForwardBatch` 的关键字段（input_ids、req_pool_indices、seq_lens、out_cache_loc、attention metadata 等）
3. 一次 forward 内部 ModelRunner 怎么调起 attention backend
4. 推荐用 `flashinfer_backend.py` 做例子：怎么从 forward_batch 提取 `cu_seqlens`、`page_table`，怎么调 prefill kernel / decode kernel
5. 解答上一节末尾留的两个思考题：
   - 思考题 1：碎片化的 slot id 对 kernel 读取性能的影响（→ paged attention 的间接寻址、kernel 的 gather 优化）
   - 思考题 2：MIXED batch 里需要哪些字段才能让同一个 kernel 调用处理 prefill + decode 两种 token

源码导航起点：
- `model_executor/forward_batch_info.py:282` `ForwardBatch`
- `model_executor/model_runner.py:341` `ModelRunner.forward`
- `layers/attention/flashinfer_backend.py`
- `managers/schedule_batch.py:1491` `ScheduleBatch`

---

## 用户在过去对话里留下的两道思考题（未解答）

> **思考题 1**：`req_to_token[r, :n]` 拿到的 slot id 在 KV pool 里是离散的（如 `[s37, s184, s9211, ...]`）。这种碎片化的物理位置对 attention kernel 读取会不会慢？SGLang/FlashInfer 怎么处理？
>
> **思考题 2**：一个 MIXED batch 里有 Req X（decode 1 token）和 Req Z（prefill 256 token）。`ForwardBatch` 应该长什么样才能让 attention kernel 用同一份调用处理这两种 token？需要哪些必要字段？

**下一节开讲前先问用户的答案，再顺着他答案讲解**。这是已经建立的对话节奏。

---

## 跨机器迁移上下文的方式（用户已选）

- ✅ 架构文档 + 本进度备忘已 commit 到 git 仓库的 `.claude/notes/` 下，通过 GitHub 同步到新机器
- ⚠️  本地的 `~/.claude/projects/<encoded-project>/memory/` 目录**不会自动同步**——如果用户在新机器上想要"记忆持续"，把上面"用户画像"和"教学偏好"两节的内容当作 memory 使用，并在首次合适时机用 Write 工具持久化到新机器的 memory 目录。

---

## 备用：如果用户想从更高层入手

虽然预定下一节是 ForwardBatch，但用户也可能想换方向。可能的分叉：

- "想看一个真的模型 forward 怎么实现的" → 推荐 `models/llama.py`（最简单）
- "想看 RadixCache 的 match_prefix 算法细节" → `mem_cache/radix_cache.py:334`
- "想理解 TP 怎么切" → 从 `layers/linear.py` 的 `RowParallelLinear`/`ColumnParallelLinear` 入手
- "想理解 speculative decoding 怎么省时间的" → `speculative/eagle_worker.py` + 上一节讲过的"decode 是 memory-bound、闲着算力"

让用户决定方向。
