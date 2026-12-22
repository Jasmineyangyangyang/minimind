# MiniMind 与个性化驾驶后训练学习教案

## 从哪里接着学

- [x] 已部署 MiniMind 环境，并运行 `python eval_llm.py --load_from jingyaogong/minimind-3 --device cpu --max_new_tokens 64`。这是已完成的推理验收。
- [ ] 下一次先做第 1 课的 Git 状态记录和第 2 课的模型数据流，再做第 3 课的四回答采样和手算优势。
- [ ] 真实模型 GRPO/CISPO 练习和驾驶选轨对照仍待做。第 3–4 课逐项完成采样、奖励、mask、log-prob、旧策略/参考策略和一次更新，第 8 课接回 01。

每课按 **读一条公式 → 找一段代码 → 运行一个对照 → 留一条实验记录** 来做。先学够解释眼前代码的理论，再运行。已经跑通的环境和推理直接复用。

**今天从[第 1 课](#第-1-课-git-基线与实验目录)开始。** 先记下分支、提交号和 Python 路径。还有 25 分钟就做[两条轨迹的一步更新](#0a运行小实验所需的环境)，看冻结层和预测头的梯度有什么区别。

全文用“第几课”表示 MiniMind 学习进度，用“阶段”表示博士驾驶项目的实验进度。下文的 01 都指这项 ReCogDrive 实验。项目练习可穿插完成，耗时单列，已经记过的结果直接复用。

| 首轮顺序 | 在本页学到哪里 | 驾驶项目怎样接上 |
|---|---|---|
| 1 · 10 h | [Git](#第-1-课-git-基线与实验目录) → [架构与词嵌入](#第-2-课-你已经跑起来的-minimind-是什么架构) → [原生权重](#准备第-3-课的原生权重) → [脚本](#保存实验脚本)，运行 inspect、sft、kv | [0A 梯度](#0a运行小实验所需的环境) → [0B 样本与架构](#0b先理解一条样本再理解模型)，画出哪些数据只在训练时可见 |
| 2 · 13 h | [四回答采样](#第-34-课-真实模型的四回答采样和第一次策略更新) → [同批回放](#第-4-课回放同一批回答) | 区分监督信号、奖励和梯度，保留混合组与同分组 |
| 3 · 4 h | [第 8 课合成选轨](#第-8-课-从回答采样到驾驶选轨) | [阶段 1 的五个原理](#1在本机学透五个原理并做对应-demo)，复用八条候选，说明选轨与生成的区别 |
| 4 · 12 h | [第 9 课 RSI](#第-9-课-从-minimind-到驾驶中的递归自我改进) | 固定评价器和预算，写出四组对照设计 |
| 5 · 5 h | [第 5 课剩余内容](#第-5-课-推理精度和优化器) → [蒸馏](#第-6-课-从-opd-到-mopd) → [并行与调度](#第-7-课-从一组-rollout-到规模化强化学习) | 区分语言模型 KV、视觉特征和轨迹评分缓存 |
| 项目实做 · 另计 | [实施清单](#当前学习与实施顺序) → [数据拆分](#2确定小数据拆分和获取方式) → [费用与停止条件](#租卡费用存储费用与停止条件) → [首次租卡](#阶段-3第一次短租-gpu验证原始模型) → [同池评价](#阶段-4关掉-gpu在-mac-上核实偏好差异) | 先做 Base IL 和偏好重排，按[验收清单](#完成状态与最小项目成果)决定是否继续训练 |

随用随查 · [Lambert 课程与进度](#nathan-lambert-课程索引与原有学习状态) · [驾驶论文与代码](#原理学习资源与掌握标准) · [Karpathy 六步法](#第-2-课加练-karpathy-的神经网络训练六步法)

### 学习路线与课时

**首轮 44 小时，含 RSI。** 课程正文按上表的实际学习顺序排列，保留原课号便于对照旧记录。下表的 16 小时深入练习和六步法 6 小时另计。驾驶项目按文末的验收清单记录。

第一轮使用 `conda activate minimind-rl`，无需执行 `uv init`。已经跑通的 Hugging Face 推理与本地教学脚本所需的 `out/full_sft_768.pth` 是两种权重格式。第 2 课读完 Dense 和 RoPE 后，直接跳到[原生权重](#准备第-3-课的原生权重)和[保存实验脚本](#保存实验脚本)。先跑 `inspect → sft → kv → rollout → update`。各命令独立重载权重，上一步的更新不会自动传到下一步。正式预训练需要另查 `datasets` 等依赖。

按实际顺序累计，第 1、2 课加 KV 共 10 小时，做完第 3、4 课共 23 小时，完成第 8 课共 27 小时，做完 RSI 共 39 小时，补完第 5–7 课共 44 小时。表中的前四课 22 小时未计提前做的 KV。你可以用驾驶规划里熟悉的「同一场景、多个候选、评分、选轨」理解采样。重点补两个差异，概率在哪一维计算，评分之后究竟有没有更新网络。

| 顺序 | 主线小时 | 深入另加 | 主线时间怎么分 | 闭卷验收与深入选题 |
|---|---:|---:|---|---|
| 1 Git | 2 | 0 | 半小时查状态，半小时建目录，1 小时看差异与复现记录 | 说清代码和权重版本、哪些文件会提交 |
| 2 架构 | 7 | 2 | 2 跟踪张量，2 注意力与 RoPE，2 真实前向与 SFT，1 复画 | 画出首个回答 token 的来源。深入做 MoE 路由 |
| 3 采样 | 5 | 2 | 1 区分反馈，2 跑四回答，1 手算优势，1 查 mask | 还原有效位置。深入做 LoRA、DPO |
| 4 更新 | 8 | 2 | 2 推梯度，2 对照源码，2 跑更新，2 查全同分与 KL | 解释零 loss 与零梯度。深入逐行查 PPO 的 GAE |
| 5 推理与数值 | 3 | 4 | 1 KV 对齐，1 精度，1 AdamW | 算 KV 字节。深入做 YaRN、量化、Muon |
| 6 蒸馏 | 1 | 2 | 半小时算教师分差，半小时解释方向 | 区分 MoE 和多教师。深入做分阶段实验设计 |
| 7 规模化 | 2 | 4 | 1 画闭环，1 算等待与版本差 | 解释样本过期。深入看 Forge、树和硬件 |
| 8 驾驶迁移与 Git | 4 | 0 | 2 同池重排，1 复述差异，1 检查提交和 PR | 写一页方法对照与尚未验证的假设 |
| **合计** | **32** | **16** | **前四课 22 小时** | **前八课 48 小时** |

每周 4 次、每次 2 小时，首轮约 5.5 周。再加 16 小时深入练习和 6 小时六步法，全部 66 小时，约 8.25 周。另预留 4–8 小时处理依赖、权重或采样同分。估算含选段阅读和 CPU 小实验，不含从头预训练、真实多教师部署、驾驶项目独立练习、数据准备或 GPU 实训。若第 2 课结束仍说不出每一维含义，先把深入课时挪给形状练习。

**每次两小时**　先闭卷 10 分钟画昨天的图，用 20 分钟读一个公式，25 分钟找源码的输入输出，45 分钟做只变一个条件的对照，最后 20 分钟写下预测、实测、差异原因和下一条命令。隔天先重新推一次出错的地方。

**第一次只做第 1 课。** 记录分支和 Python 路径，把两张图抄下来，圈出未知量。第二次做第 2 课的注意力实验。读完 RoPE 后，首轮跳过 MoE 和[六步法加练](#第-2-课加练-karpathy-的神经网络训练六步法)，按上方路线准备权重，完成 inspect、sft 和 kv。第 3 课再回头读奖励与优势。

```text
模型怎样生成一个动作
文本 → 模板 → token IDs → embedding → 8 × [注意力残差 → FFN 残差]
     → RMSNorm → LM head → 最后一行 logits → 采样一个 ID → 追加到前缀 ↺

模型怎样从一次尝试中学习
同一题 → 采样策略生成 4 条回答 → verifier 给 4 个奖励 → 组内优势
          ↓ 保存 ID、有效位置和旧 logp                  ↓ 广播到 token
当前模型对同一序列打分 → 新旧概率比 → 策略损失 + 冻结参考约束
                                     ↓ backward → AdamW.step → 下一版策略
驾驶迁移  同一场景 → 固定候选池 → 两套规则各选一条 → 比较结果（到此没有反传）
```

### 前置知识怎么补

你的下一步是 **Transformer 的最小数据流 → RoPE → 四回答采样前的 RLAIF/RLVR 区分**。先能跟着一段输入走到 logits、解释位置偏移，以及指出奖励从哪里来，就可以继续做第 3–4 课。读论文时先读下面指定的段落或公式，再回本地搜函数。YaRN 的长上下文评估放到 KV cache 之后，MoE 路由做一次随机小张量实验即可。LoRA、DPO 和蒸馏按表顺序补。

| 什么时候学 | 学到哪一步 | 实践入口 |
| --- | --- | --- |
| 第 2 课，先补 | Transformer、mask、GQA 和 RoPE | [用张量追踪模型](#transformer-和-pytorch-最小前置) · [验证相对位置](#rope为什么注意力需要位置) |
| 第 2 课末，选做 | MoE 选专家、权重合并、参数与计算量 | [跑一层 MoE](#moe从-dense-前馈到按-token-选专家) |
| 第 3 课采样前 | RLAIF、RLVR、RLHF、奖励模型与偏好数据的来源 | [学习信号的分类](#pretrainsftloradporlaif-各管什么) |
| 第 5 课 KV cache 后 | 位置外推、位置插值和 YaRN 频率混合 | [检查同一 RoPE 频带的变化](#yarn把训练时的位置规律扩展到长上下文) |
| 四回答更新后 | DPO 的成对 loss、LoRA 参数适配、教师蒸馏 | [后训练选读](#pretrainsftloradporlaif-各管什么) · [第 6 课](#第-6-课-从-opd-到-mopd) |

### 去哪里找技术材料

本次核对了 MiniMind-3 官方仓库、README 和模型发布页，未找到这个文本模型单独发布的技术报告。官方 README 架构说明、模型卡、本地 `MiniMindConfig` 和训练代码足以作为这份教案的依据。MiniMind-O 有单独报告，属于语音扩展。MiniMax M4 报告用于后面的规模化案例。

- [MiniMind 官方仓库和架构说明](https://github.com/jingyaogong/minimind)
- [MiniMind-3 模型卡](https://huggingface.co/jingyaogong/minimind-3)
- [本地模型实现](model/model_minimind.py)
- [MiniMax M4 技术报告](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) · [Forge V2.0](https://www.minimax.io/blog/forge-v2)

### 按问题读论文与开源代码

每次只读一行。先读摘要中作者要解决的问题，再找下表提示的公式或图，遮住论文用自己的符号重写，最后标出本地实现的一处简化。右列是练习对照点，MiniMind 只实现其中部分思想。主线先读带 ★ 的四篇，其他按需查。

| 课 | 论文原题 | 本地开源代码与阅读问题 |
|---|---|---|
| 2 ★ | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | [Attention.forward，画 causal mask](model/model_minimind.py) |
| 2  | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | [repeat_kv，画出 8 对 4 的头映射](model/model_minimind.py) |
| 2 ★ | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | [apply_rotary_pos_emb，验证相对位置](model/model_minimind.py) |
| 2  | [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) | [MOEFeedForward，统计各专家接收量](model/model_minimind.py) |
| 3  | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | [apply_lora，筛选目标矩阵](model/model_lora.py) |
| 3  | [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) | [calculate_rewards，区分 AI 评审和规则](trainer/train_grpo.py) |
| 3  | [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) | [dpo_loss，标出两个回答的符号](trainer/train_dpo.py) |
| 4  | [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) | [lastgaelam，手算最后两步](trainer/train_ppo.py) |
| 4  | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | [ppo_train_epoch，找 min 与取负后的 max](trainer/train_ppo.py) |
| 3 ★ | [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) | [grouped_rewards，标出每组维度](trainer/train_grpo.py) |
| 4 ★ | [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) | [clamped_ratio，圈出 detach](trainer/train_grpo.py) |
| 5  | [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) | [precompute_freqs_cis，找频率混合](model/model_minimind.py) |
| 5  | [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | [AdamW，追踪 weight_decay 和 lr](trainer/train_full_sft.py) |
| 6  | [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | [distillation_loss，核对温度和 KL 方向](trainer/train_distillation.py) |

读到第 7 课再打开 [MiniMax M4 技术报告](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)，按 MSynth → CISPO → MOPD → Tree-MSA 搜索。每个术语写一行「输入、输出、减少了哪种代价、还有什么风险」。用 [Forge 系统说明](https://www.minimax.io/blog/forge-v2) 核对调度，用 [ReCogDrive 代码](https://github.com/xiaomi-research/recogdrive) 对照任务。不要将技术报告中的系统当作本地已装好的训练框架。

## 第 1 课 Git 基线与实验目录

在你已经能运行 MiniMind 的那个终端逐步执行。新开 zsh 时先执行下面第一行，后续含尾部注释的命令才可以整行粘贴。本次检查时你已在 `study/mini-rl`，`origin` 是自己的 fork，`upstream` 是官方仓库。检查时还看到了 `README.md` 和 `.vscode/` 的本地改动，提交前以你的实时状态为准。

```zsh
setopt interactivecomments
cd "/Users/jiaxin/JiaxinCode/FindJob/找工作/秋招管理/minimind"  # 进入已有 clone
pwd                                                        # 验证当前工作目录
git status --short --branch                                # 查看分支、暂存与未跟踪文件
git remote -v                                               # 核对拉取和推送各自指向哪个仓库
git log -5 --oneline                                        # 查看最近五次提交
git rev-parse HEAD                                          # 把完整提交号记作实验基线
python -c 'import sys, torch, transformers; print(sys.executable, torch.__version__, transformers.__version__)' # 确认正在用已部署的 Python
```

如果导入失败，先回到你之前成功运行 `eval_llm.py` 的环境。已有 clone 无需再次 fork。下面两条用于观察上游变化，读完差异后再决定是否合并。实验进行中可以保持当前 commit。

```zsh
git fetch upstream                                         # 下载官方更新，刷新远端跟踪分支
git log --oneline HEAD..upstream/master                     # 查看官方 master 中当前分支尚未包含的提交
```

课程脚本和实验结果用单独目录保存。需要并行比较两个源码版本时，再用 `git worktree list` 查看现有检出目录。日常一条学习分支就能做完本教案。

Git 四个动作分别对应：`fetch` 更新远端跟踪分支，`add` 选择下次提交的改动，`commit` 写入本地分支历史，`push` 更新远端分支。需要让出工作区继续别的任务时，可先用 `git status` 检查改动，再按需贮藏。VS Code 「更改」旁的加号对应 add，「提交」对应 commit，「贮藏更改」对应 stash。现在的实验可以在既有分支继续，无需为开始学习而贮藏文件。

```zsh
export MM_REPO="$PWD"                                       # 记录仓库根目录，供练习脚本引用
export MM_LAB="$HOME/minimind-rl-lab"                       # 本地练习文件位置，位于 Git 仓库外
mkdir -p "$MM_LAB"                                         # 准备脚本和运行日志目录
mkdir -p out                                               # 官方 .gitignore 已忽略此权重目录
```

### 换一个终端怎样继续

每个代码块去掉围栏后粘贴，遇到 `python - <<'PY'` 一直到单独一行 `PY` 一起复制。引号让 shell 原样传递 Python 代码。若停在 `heredoc>`，检查结束行是否顶格。

```zsh
setopt interactivecomments                                 # 允许交互式 zsh 识别注释
cd "/Users/jiaxin/JiaxinCode/FindJob/找工作/秋招管理/minimind"  # 回到已有仓库
export MM_REPO="$PWD"                                      # 子进程通过 os.environ 读取根目录
export MM_LAB="$HOME/minimind-rl-lab"                      # 复用练习目录
command -v python                                          # 和上一次记录的解释器路径对比
git status -sb                                             # -s 简洁输出，-b 显示分支
git diff --stat -- NOTES_RL.md                             # 工作区相对暂存区改了多少行
git diff --cached --stat                                   # 暂存区相对 HEAD 的变化
git grep -nE 'class MiniMind|def generate' -- model/model_minimind.py # -n 带行号，-E 支持 | 表示或
```

找不到 python 时，若用 Conda，先执行 `conda env list` 查看已有环境，再用 `conda activate 环境名` 替换成成功推理的那个环境。缺少 rg 时对已跟踪文件可把 `rg -n` 改用 `git grep -nE`。Git 状态第一列是暂存变化，第二列是工作区变化，`??` 是未跟踪。先看差异，提交留到第 8 课。

**驾驶练习 · 可选并行。** 先用两条合成轨迹验证一次反向传播。只学语言模型时可直接进入[第 2 课](#第-2-课-你已经跑起来的-minimind-是什么架构)。

### 0A：运行小实验所需的环境

现在从这个小任务开始：在独立 Python 环境用 CPU 跑一个小网络，保存解释器路径、张量 shape、loss、梯度和一步更新前后的参数。再画两条同一路段、减速时机不同的合成轨迹，手算一个时刻的速度或加速度，对照脚本输出。两项可复现后，再按[阶段 0B](#0b先理解一条样本再理解模型)画数据流。

现有 `minimind-rl` 环境能导入 torch 就可直接复用，后续 ReCogDrive 的依赖另建环境。若缺少 PyTorch，再按下文准备。使用已有 Conda/Miniforge 或独立 venv，按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择当前支持的 macOS Python 版本。先用 CPU、FP32 跑通，安装后再检查 `torch.backends.mps.is_available()`。MPS 小实验不兼容时先回 CPU，不为此租 GPU。

**0A 动手练习，约 25 分钟。** 每秒记录一次纵向位置。先手画位置曲线，预测哪条轨迹在第 2 个区间的平均速度更低。用区间平均速度作输入，预测相邻区间的速度变化率。

```zsh
conda activate minimind-rl                                  # 使用已装 PyTorch 的环境
python - <<'PY'                                             # 只在内存中更新一个小网络
import sys, torch
from torch import nn
print(sys.executable, sys.version, torch.__version__)        # 记录复现环境
torch.manual_seed(7)                                         # 固定线性层初始值
x = torch.tensor([[0., 9., 16., 22.], [0., 10., 19., 25.]]) # [两条轨迹, 四个时刻]，米
dt = 1.0                                                    # 相邻位置间隔，秒
v = x.diff(dim=1) / dt                                      # [2,3]，区间平均速度
a = v.diff(dim=1) / dt                                      # [2,2]，相邻速度差除以时间
print("v", v, "a", a)
features = nn.Linear(3, 4).requires_grad_(False)             # 模拟冻结的特征提取器
head = nn.Linear(4, 2)                                      # 只训练这个预测头
net = nn.Sequential(features, head).eval()                   # eval 仍允许计算梯度
opt = torch.optim.SGD(head.parameters(), lr=0.01)            # 学习率控制每次更新的幅度
opt.zero_grad(set_to_none=True)                              # 清空之前的梯度
old = head.weight.detach().clone()                          # 保留更新前的独立副本
pred = net(v / 10)                                          # 以 10 m/s 为固定尺度
loss = nn.functional.mse_loss(pred, a)                      # 四个输出位置的均方误差
loss.backward()                                             # 反向传播，此时参数尚未更新
assert all(p.grad is None for p in features.parameters())
print(pred.shape, loss.item(), head.weight.grad.norm().item())
opt.step()                                                  # 对预测头执行一步 SGD
with torch.no_grad():                                       # 复测无需保留反向计算图
    print("新损失", nn.functional.mse_loss(net(v / 10), a).item())
    print("首个权重前后", old[0,0].item(), head.weight[0,0].item())
    torch.testing.assert_close(head.weight, old - 0.01 * head.weight.grad)
PY
```

核对 $v_t=(x_{t+1}-x_t)/\Delta t$。A 的区间速度为 9、7、6，B 为 10、9、6。第二区间 A 更慢，仅凭这些离散位置无法精确确定瞬时速度。最后一行检查 $W_1=W_0-\eta\nabla_W L$。这个练习用已知轨迹验证差分与梯度，不能拿未来速度作为真实规划器的推理输入。

- [ ] 记录解释器路径与 Python/PyTorch 版本；完成矩阵乘法、loss、`backward()` 和一步优化器更新。
- [ ] 比较 `eval()`、`no_grad()` 与 `requires_grad=False`，检查冻结参数和可训练参数的梯度。
- [ ] 单独建项目工作目录，把代码、小数据、图表、运行记录分开；不向笔记目录下载大数据。

资料：[PyTorch 入门](https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)、[Autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)。学到能说清每个张量的维度、loss 对谁求导、优化器修改谁即可，不要求先学完分布式或 CUDA 编程。

## 第 2 课 你已经跑起来的 MiniMind 是什么架构

你使用的 **MiniMind-3 Dense** 是约 64M 参数的 **decoder-only Transformer**。本地默认结构为 8 层、隐藏维 768、词表 6,400、8 个 Q 头、4 个 KV 头、每头 96 维。GQA 让每个 KV 头供两个 Q 头使用，缓存按 KV 头计。MoE 是单独变体，读到路由代码时先确认当前 `use_moe`。默认 Dense 路径使用普通 FFN。核对 [MiniMindConfig](model/model_minimind.py) 和 [模型卡](https://huggingface.co/jingyaogong/minimind-3)。

1. **Tokenizer 与 embedding。** 文本先变成整数 ID。用 ID 查 embedding，`[B,T] → [B,T,768]`。`B` 是批大小，`T` 是 token 数。token 和字、单词没有一对一关系。
2. **Decoder block。** 本地实现先 RMSNorm 再做注意力和残差，随后再做 RMSNorm、前馈和残差。`Q=XW_Q, K=XW_K, V=XW_V`，代码对 Q/K 做归一化和 RoPE，再算注意力。`M` 是 causal mask，未来位置加负无穷，使其 softmax 权重为零。
   $$
   \operatorname{RMSNorm}(x)=\gamma\odot x/\sqrt{\operatorname{mean}(x^2)+\epsilon},
   \qquad
   \operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(QK^\top/\sqrt{d_h}+M\right)V.
   $$
3. **RoPE 和前馈。** RoPE 对 Q/K 按位置旋转，内积包含相对位置信息，因为 `(R_iq)^\top (R_jk)=q^\top R_i^\top R_j k`，同频旋转满足 `R_i^\top R_j=R_{j-i}`。Dense 的 SwiGLU 前馈把门控支路和上投影逐元素相乘，再下投影。
   $$
   \operatorname{FFN}(x)
   =W_{\rm down}\big[\operatorname{SiLU}(W_{\rm gate}x)\odot(W_{\rm up}x)\big].
   $$
4. **输出与自回归。** LM head 输出 `[B,T,Vocab]` 的 logits，本地默认与输入 embedding 共享权重。在位置 `t` 产生的 logits 预测下一个 token。给定 prompt `x`，语言模型策略可分解为
   $$
   \pi_\theta(y\mid x)=\prod_t \pi_\theta(y_t\mid x,y_{<t}),
   \qquad
   \log\pi_\theta(y\mid x)=\sum_t \log\pi_\theta(y_t\mid x,y_{<t}).
   $$

   **VCubingX 视频练习。** 暂停在候选词和概率的画面，先说出「这些概率以哪段前文为条件」。再想象词表只有三项，下一步 logits 是 $(0,0,0)$，每项概率都是 $1/3$。若第二项变成 $\ln 2$，softmax 后它的概率是多少？手算得 $2/(1+2+1)=1/2$。后面运行 inspect 时，用同样的方法理解最后一行 logits 和 top-5 概率。完整词表的概率和是 1，只显示前五项时通常小于 1。[VCubingX 原视频，语言模型与 n-gram](https://www.youtube.com/watch?v=1il-s4mgNdI)

5. **预训练与 SFT。** 两者都可以用 next-token 交叉熵。预训练从文本学习续写，SFT 用对话示范，MiniMind 的 `SFTDataset` 把 prompt 等不计损失的位置标为 `-100`。设 `m_t` 为监督 mask：
   $$
   L_{\rm SFT}=-\frac{\sum_t m_t\log\pi_\theta(y_t\mid x,y_{<t})}{\sum_t m_t}.
   $$
   `loss.backward()` 计算梯度，`optimizer.step()` 更新参数，`zero_grad()` 清理梯度。梯度累积时，多个 microbatch 的梯度累在一起，最后才 step。代码入口是 [模型 forward](model/model_minimind.py)、[SFTDataset](dataset/lm_dataset.py) 和 [SFT 训练](trainer/train_full_sft.py)。

### 从 GloVe 的 tower 到 MiniMind 的上下文表示

截图里的 GloVe 用整个英文词查一行 50 维向量。现在复用你已经缓存的 MiniMind-3，在 CPU 上把同一个英文词从文本一直追踪到最后一个 Transformer 块。本实验直接用现有推理环境，无需安装 gensim。

**第一步　先拆词。** 在跑代码前先猜一下，单独输入 `tower` 和前面多一个空格的 ` tower` 会有几个 token？

```zsh
setopt interactivecomments                                 # 允许在交互式 zsh 粘贴行尾注释
cd "/Users/jiaxin/JiaxinCode/FindJob/找工作/秋招管理/minimind"  # 让 model 指向本地 tokenizer 目录
conda activate minimind-rl                                 # 使用已部署的 Python 环境
python - <<'PY'                                            # 将这里到 PY 的代码交给当前 Python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model")               # 只读取 tokenizer
for text in ("tower", " tower"):
    ids = tok.encode(text, add_special_tokens=False)        # 去掉额外控制符，观察原始文本
    print(repr(text), ids, tok.convert_ids_to_tokens(ids), repr(tok.decode(ids)))
PY
```

本地结果为 `tower → t(119) + ower(2257)`，而 ` tower → Ġto(364) + w(122) + er(311)`。这里的 Ġ 表示前导空格。分词器按已学到的子词组合切分，所以后面的句子实验要重新打印整句的 ID。

**第二步　定位查表与逐层更新的代码。** 给定 token ID 序列 $i_0,\ldots,i_{T-1}$，嵌入矩阵 $E$ 的每行代表一个词表项，位置 $p$ 的输入向量就是 $E[i_p,:]$。单独的 tower 会查两行，按顺序得到形状为 $2\times768$ 的张量。

```zsh
git grep -nE 'nn.Embedding|self.embed_tokens\(input_ids\)|for layer,|self.norm\(hidden_states\)' -- model/model_minimind.py # 依次找建表、查表、经过各层、最终归一化
```

**第三步　用真实权重比较。** 下面用 Transformers 加载已缓存的官方格式，和本地原生实现对照。代码先确认这几个输入在两套 tokenizer 中得到相同 ID，再验证直接取权重矩阵的行和调用 embedding 层结果一致。把下面一整块放进终端。

```zsh
python - <<'PY'                                            # 仅使用 CPU 和本地缓存，打印 token 与向量差异
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "jingyaogong/minimind-3"
tok = AutoTokenizer.from_pretrained("model")                # 仓库内的 tokenizer
official = AutoTokenizer.from_pretrained(name, local_files_only=True)
net = AutoModelForCausalLM.from_pretrained(name, local_files_only=True,
                                           dtype=torch.float32).eval()  # CPU，关闭 dropout
table = net.get_input_embeddings()                         # 对应原生 MiniMind 的 net.model.embed_tokens
print("表形状", tuple(table.weight.shape))
def inspect(text):
    ids = tok.encode(text, add_special_tokens=False)        # 不加聊天模板，位置从 0 数
    assert ids == official.encode(text, add_special_tokens=False)
    x = torch.tensor([ids])                                 # [1, T] 的整数索引
    with torch.inference_mode():
        e = table(x)                                        # [1, T, 768]
        torch.testing.assert_close(e[0], table.weight[x[0]]) # 逐 ID 取行与 embedding 层等价
        h = net(x, output_hidden_states=True, use_cache=False).hidden_states[-1]
    print(text, list(zip(range(len(ids)), tok.convert_ids_to_tokens(ids), ids)))
    return ids, e[0], h[0]                                  # h 是末层归一化后的表示
ids, e, _ = inspect("tower")
for i, token_id in enumerate(ids):
    print("行号", token_id, "前五维", e[i, :5].tolist())    # 每个子词单独占一行
a, ea, ha = inspect("The stone tower.")
b, eb, hb = inspect("The tall tower.")
p = len(a) - 2                                              # 句号之前，即 tower 的最后一个子词
assert len(a) == len(b) and a[p] == b[p] == 311
print("位置和 ID", p, a[p])
print("输入最大绝对差", (ea[p] - eb[p]).abs().max().item())
print("末层最大绝对差", (ha[p] - hb[p]).abs().max().item())
print("末层余弦相似度", torch.cosine_similarity(ha[p], hb[p], dim=0).item())
c, _, hc = inspect("The stone tower!")                     # 对照组，只改目标之后的标点
assert a[:p+1] == c[:p+1]
torch.testing.assert_close(ha[p], hc[p], atol=1e-5, rtol=1e-5)
print("只改后缀时末层最大绝对差", (ha[p]-hc[p]).abs().max().item())
PY
```

**第四步　解释结果。** 两句话的 tower 都占第 3、4、5 位（从 0 数），都切成 Ġto、w、er。比较最后一个子词 er，此时因果注意力已能访问完整的 tower 以及前面的修饰词。这里取的是一个位置的隐藏状态，不额外对三个子词求平均。

| 比较对象 | CPU 实测 | 为什么 |
|---|---:|---|
| stone 换成 tall，位置 5 的输入向量最大绝对差 | 0 | 两处都取 $E[311,:]$ |
| 同一位置的末层表示最大绝对差 | 约 2.9284 | 此位置可以关注前文；经过各层注意力、前馈和残差更新后，两条前缀得到不同表示 |
| 两个末层表示的余弦相似度 | 约 0.9052 | 衡量向量方向接近程度，1 表示同方向；这个数不能解读成两句有 90.52% 相同的含义 |
| 固定前缀，只把句尾句号换成叹号，位置 5 的末层差 | 0 | 因果遮罩限制位置 5 只能看到自己及前面的 token |

- [ ] 能从日志指出 tower 单独出现时应取哪两行，以及放回句中为什么要重新分词。
- [ ] 能在对照中解释为什么同时固定 token ID 和位置。换自己的句子时先检查两句的切分与下标，再改代码里的 ID 断言。不同权重或数值精度可能让末层差异的具体数值变化。

**Anthropic 进阶选读，完成下节注意力实验后回看。** 在 tower 实验中，你已经看到了 er 的末层表示随前文改变。现在沿着某一个注意力头追问：它从哪些位置读取，又从那些位置带回了什么？论文把前一个问题称为 QK circuit，把后一个问题称为 OV circuit。对目标位置 $i$，先由 Q、K 得到各来源位置的权重 $a_{ij}$，再计算 $\sum_j a_{ij}v_j$，经过输出投影写回残差流。权重很大的位置，其实际贡献还取决于 value 向量和输出投影。先读论文里单层 attention-only 模型的 QK、OV 两段。回到 tower 记录，写下「实测了末层差异」和「若要定位某个头的贡献，还要检查哪些中间量」。[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/)

### Transformer 和 PyTorch 最小前置

**主要配套代码课：Karpathy 手写 GPT。** 打开配套仓库的 gpt.py，先只读 Head.forward。找到 q、k、v，沿着 q 与 k 的点积、遮住未来位置、softmax、权重乘 v 这四步往下读。再看 Block.forward，指出注意力输出在哪里加回输入。视频里的字符级 GPT 和本地 MiniMind 都可以沿这条路径阅读。[原视频](https://www.youtube.com/watch?v=kCc8FmEb1nY) · [课程代码](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py)

```zsh
rg -n 'scores = \(xq|scores.device\).triu|softmax\(scores|o_proj\(output|hidden_states \+= residual' model/model_minimind.py # 在仓库根目录定位打分、因果遮罩、读 V、输出投影和残差相加
```

读本地 Attention.forward 时先追显式计算 scores 的分支。遇到 scaled_dot_product_attention，可把它对应到同一组注意力运算。用下方三个 token 的练习验证：第一个位置只能读自己，第三个位置可以读前三个。随后回到上面的 QK、OV 选读，区分「读哪里」与「带回什么」。

先用自己的话按顺序说一遍 **token ID → embedding → 因果自注意力 → FFN → logits → 下一个 token**。第一轮读 Transformer 论文第 3.2.1–3.2.2 和 3.3 节，在纸上画 3 个 token 的 causal mask。论文原始结构含编码器和解码器，回到 MiniMind 时看的是 decoder-only、自注意力和逐 token 预测。再打开 [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) 的 `Attention` 对照张量维度。 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

在本地 [model_minimind.py](model/model_minimind.py) 按 `MiniMindBlock.forward → Attention.forward → FeedForward.forward → MiniMindForCausalLM.forward` 查。对输入 `[B,T,D]`，Q 的布局在转置前是 `[B,T,H_q,d_h]`，K/V 是 `[B,T,H_{kv},d_h]`。GQA 把 KV 头映射给多组查询头。默认 8 个 Q 头、4 个 KV 头，每个 KV 头供两个 Q 头使用。把 `transpose` 前后写到笔记上，注意力分数应该得到 `[B,H_q,T_q,T_k]`。本课的 PyTorch 最小工具是 `shape`、`transpose`、`matmul`、`softmax(dim=-1)`、`gather`、`backward`，用现有环境做以下小实验。

```zsh
rg -n 'class (Attention|FeedForward|MiniMindBlock)|repeat_kv|lm_head' model/model_minimind.py # 定位 block、GQA 和词表输出的入口
python - <<'PY'                                            # 在当前 Python 环境运行三 token 因果注意力
import math
import torch

x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], requires_grad=True)
q = k = v = x  # 教学中用恒等投影，真实模型的 Q/K/V 各有权重
scores = q @ k.T / math.sqrt(q.shape[-1])
future = torch.ones((3, 3), dtype=torch.bool).triu(1)
attention = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
output = attention @ v
output[-1].sum().backward()  # 只从最后位置构造一个标量来检查梯度路径
print("attention:", attention.detach())
print("output shape:", tuple(output.shape), "x.grad shape:", tuple(x.grad.shape))
assert torch.all(attention[future] == 0)
PY
```

- [ ] 能指出首个 token 可以看哪里，并说出 logits 的第 t 行为什么给第 t+1 个 token 打分。再运行本课后面的 `inspect`，对照真实模型的 logits 形状。

**终端工具也按任务补。** 继续用已经跑通 CPU 推理的 Python。用 `python -m pip show torch transformers` 看当前解释器里的库版本，用 `rg` 搜符号，用 `python 文件.py --help` 先读入口支持的参数。

```zsh
python -m pip show torch transformers                      # 确认当前环境里的 PyTorch 和 Transformers
python eval_llm.py --help                                  # 查看推理设备、采样长度和采样设置，不生成文本
(cd trainer && python train_full_sft.py --help)             # 在子 shell 进入训练目录，读取参数帮助，结束后回到仓库根目录
(cd trainer && python train_grpo.py --help)                 # 查看 rollout 组大小、loss 类型、起始权重与奖励模型路径
```

先找到 `--device`、`--from_weight`、`--data_path`、`--batch_size`、`--accumulation_steps`、`--loss_type`，各用一句话说出作用。如果只装了推理依赖，训练脚本连 `--help` 都可能因缺少 `datasets` 等导入而退出，先从源码里的 `add_argument` 查参数。本章的小练习和后面的教学脚本可继续用现有推理环境。

### 把 64M 拆到每一层

用 3 个 token 走一遍原生网络。这里创建随机模型，只看形状。先猜 K 的宽度，再执行。hook 在模块返回时读取输出，不改变参数。

```zsh
python - <<'PY'                                            # 在仓库根目录执行
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
net = MiniMindForCausalLM(MiniMindConfig()).eval()          # 本地 Dense 配置，关闭 dropout
layer = net.model.layers[0]                                # 只观察第一个 block
def observe(name):
    def show(module, inputs, output):
        print(name, tuple(output.shape))                   # Linear 只变最后一维
    return show
parts = {"embedding": net.model.embed_tokens, "Q": layer.self_attn.q_proj,
         "K": layer.self_attn.k_proj, "V": layer.self_attn.v_proj,
         "gate": layer.mlp.gate_proj, "FFN": layer.mlp, "logits": net.lm_head}
hooks = [part.register_forward_hook(observe(name)) for name, part in parts.items()]
with torch.no_grad():                                      # 无需保存梯度图
    net(torch.tensor([[1, 2, 3]]))                         # 人造 ID，B=1，T=3
for h in hooks:
    h.remove()                                             # 避免下次重复打印
print("参数量", sum(p.numel() for p in net.parameters()))  # 共享参数只计一次
print("权重共享", net.lm_head.weight is net.model.embed_tokens.weight)
PY
```

核对最后一维依次为 embedding 768，Q 768，K/V 各 384，gate 2432，FFN 768，logits 6400。注意力先把 Q 拆成 8 个头、把 K/V 的 4 个头映射到 8 个头，分数为 `[1,8,3,3]`。最后一个 3 才是 softmax 的归一化轴。把输入改成两行等长 ID，只有 batch 维加倍，参数量不变。

令 $D=768,F=2432,K=384,V=6400$，此处 K 指全部 KV 头的总宽度，V 指词表大小。共享的表占 $VD$，每层 Q/O 占 $2D^2$，K/V 投影占 $2DK$，三个 FFN 矩阵占 $3DF$，再加块归一化和 Q/K 归一化。最后还有一次 RMSNorm。

$$
N=VD+8(2D^2+2DK+3DF+2D+2\times96)+D.
$$

算完与程序对齐。若相差整张词表，先查权重共享。小差值先查 norm，缓存的位置表属于 buffer。门控里的 $\mathrm{SiLU}(z)=z\sigma(z)$，逐元素乘上另一条上投影后才降回 768，所以残差可以逐元素相加。

### RoPE：为什么注意力需要位置

RoPE 在 Q/K 的二维通道对上做旋转。第 \(m\) 个位置、第 \(i\) 个频带的角度为 \(m\omega_i\)，\(\omega_i=\theta^{-2i/d_h}\)。同一通道对的旋转满足

$$
(R(m\omega_i)q)^\top(R(n\omega_i)k)
=q^\top R((n-m)\omega_i)k .
$$

输入内容相同且相对间距相同，一起平移 Q/K 的位置后，其 RoPE 内积保持一致。正弦和余弦表可以预计算。MiniMind 的 `apply_rotary_pos_emb` 使用前后两半配对的布局，对 Q/K 应用旋转，V 直接参加后续加权求和。带缓存的 decode 要从 `start_pos` 继续取位置，才能与完整前缀重算对齐。

```zsh
rg -n 'rope_theta|precompute_freqs_cis|apply_rotary_pos_emb|start_pos' model/model_minimind.py # 从频率表追到位置切片
python - <<'PY'                                            # 用标准库验证一个二维 RoPE 内积
from math import cos, sin, isclose

def rotate(vector, angle):
    x, y = vector
    return (cos(angle) * x - sin(angle) * y, sin(angle) * x + cos(angle) * y)

def score(q_pos, k_pos, frequency=0.3):
    q = rotate((1.0, 2.0), q_pos * frequency)
    k = rotate((0.5, -1.0), k_pos * frequency)
    return sum(a * b for a, b in zip(q, k))

print(score(2, 5), score(12, 15), score(2, 6))
assert isclose(score(2, 5), score(12, 15), abs_tol=1e-12)
assert not isclose(score(2, 5), score(2, 6), abs_tol=1e-12)
PY
```

先读 RoFormer 中 Q/K 的旋转定义和相对位置推导。只跟踪一对二维通道，手算完再回本地找 cos/sin 如何广播。 [RoFormer 论文](https://arxiv.org/abs/2104.09864) · [本地 RoPE 实现](model/model_minimind.py)

### MoE：从 Dense 前馈到按 token 选专家

Dense 的同一层 FFN 处理所有 token。MoE 的路由器先给每个 token 产生专家分数，再选 Top-K。令 \(E_i(x)\) 是第 \(i\) 个专家，\(S(x)\) 是被选中的集合，前向可以写为

$$
p(x)=\operatorname{softmax}(W_rx),\qquad
S(x)=\operatorname{TopK}(p(x),k),\qquad
y=\sum_{i\in S(x)} w_i E_i(x).
$$

MiniMind 本地默认配置里的 MoE 变体是 **4 个专家、Top-1**。若 `norm_topk_prob=True`，本地 Top-1 分支用 `p-p.detach()+1`，所以前向权重是 1，同时给路由器的被选中分数留下梯度。Top-K 的**索引**仍是离散选择。代码再按专家归集 token，用 `index_add_` 合并输出。训练时另有路由辅助损失，用选择频率和平均路由分数来缓解负载集中。总参数要算全部专家，每个 token 在专家部分只执行被选中的专家，还要执行注意力等共有模块，所以总模型不能直接乘 `k/N`。第 7 课的 M4 领域专家又是另一回事，那里每位专家是一整个独立训练的策略。

```zsh
rg -n 'num_experts|class MOEFeedForward|topk_weight|index_add_|aux_loss' model/model_minimind.py # 找配置、选取、合并和辅助 loss
python - <<'PY'                                            # 调用本地真实 MoE 层，使用小维度随机参数
import torch
from model.model_minimind import MiniMindConfig, MOEFeedForward

torch.manual_seed(42)
config = MiniMindConfig(hidden_size=32, use_moe=True, moe_intermediate_size=64)
layer = MOEFeedForward(config).eval()
x = torch.randn(1, 12, config.hidden_size)  # 1 条序列、12 个 token
with torch.no_grad():
    probabilities = layer.gate(x).softmax(dim=-1)
    experts = probabilities.argmax(dim=-1)
    output = layer(x)
print("probs / output:", tuple(probabilities.shape), tuple(output.shape))
print("各专家 token 数:", torch.bincount(experts.flatten(), minlength=config.num_experts).tolist())
assert output.shape == x.shape
PY
```

- [ ] 把两个 token 的专家 ID 记下来，解释为何两者可以用不同的 FFN。把随机种子换一次，观察专家负载。这个实验使用随机权重，看的是路由和形状。

先读 Switch Transformer 的路由定义和负载均衡，跟着本地 `MOEFeedForward` 看 Top-1 具体如何实现。将来再比较两份不同模型的专家数和共享专家，当前 Dense 权重仍按 Dense 路径加载。 [Switch Transformers 论文](https://arxiv.org/abs/2101.03961) · [本地 MoE 实现](model/model_minimind.py)

**课末可选背景阅读。** Art of the Problem 的 Brit Cruise 用早期语言模型和循环神经网络的实验串起 ChatGPT 的技术历史。带着一个问题看：模型读到当前词时，前面的信息从哪里来？画两幅小图，RNN 把上一时刻的隐藏状态传到当前时刻，因果自注意力让当前位置按权重读取可见前缀。最后用这两幅图解释，为什么 tower 实验改变前文会影响 er。截图中的标题写作 *30 Year History*，作者频道的长版标题为 *The 35 Year History of ChatGPT*。[Art of the Problem 原视频](https://www.youtube.com/watch?v=OFS90-FX6pg)

**把模型图换成驾驶规划图。** 对照 token → 隐状态 → logits，追踪图像和车辆状态怎样进入规划器。这里只读代码，不下载驾驶数据。

### 0B：先理解一条样本，再理解模型

阅读 [ReCogDrive 论文](https://arxiv.org/abs/2506.08052)和[官方训练说明](https://github.com/xiaomi-research/recogdrive/blob/main/docs/Train_Eval.md)，先抓住：Stage 1 学驾驶相关视觉语言表示；Stage 2 用示范训练规划器；Stage 3 用候选轨迹评分更新规划器。本项目复用已训练好的 Stage 1/2，不从头复现其全部训练。

| 顺序 | 代码入口 | 要回答的问题 |
| --- | --- | --- |
| 1 | [Agent 配置](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/planning/script/config/common/agent/recogdrive_agent.yaml) | 模型规模、采样器、预测时域是什么 |
| 2 | [Feature/Target Builder](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_features.py) | 历史输入、未来监督、坐标与单位怎样定义 |
| 3 | [Backbone](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_backbone.py) | 图像、提示与状态怎样变成隐藏特征 |
| 4 | [Agent forward/优化器](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_agent.py) | 特征怎样进动作头，哪些参数实际更新 |
| 5 | [Diffusion Planner](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_diffusion_planner.py) | 监督 forward、生成、去噪链、log-prob、RL loss 如何连接 |

当前公开配置预测 4 秒，每 0.5 秒一个点，共 8 点；动作维为 3。第三维语义、归一化、车身参考点还要按实际样本核对，不能把 `8×3` 当成类别。`cam_type=single` 的真实相机输入以 Feature Builder 为准，不照论文总架构臆测所有相机都生效。

- [ ] 自己画出“当前可用输入 → 冻结 VLM → 规划器 → 轨迹 → 评分”的数据流图。
- [ ] 给一条样本填写图像来源、输入时刻、历史范围、输出单位、未来 target；指出哪些量推理时不可用。
- [ ] 没运行过的 shape 写“源码静态推导”，第一次 GPU 后再补实测值。

## 准备第 3 课的原生权重

第 2 课收尾时，先准备权重，跳到[保存实验脚本](#保存实验脚本)，跑完 inspect、sft、kv 就停。接着回到[第 3–4 课开头](#第-34-课-真实模型的四回答采样和第一次策略更新)读奖励和优势，再采样。

为了对齐本地 `model_minimind.py` 并访问它的原生缓存接口，额外取同系列的 **原生 Dense SFT 权重**。前面你已经运行过的是 Hugging Face Transformers 格式。只取下面一个权重文件。权重与上游格式可能随版本更新，脚本严格检查键和 shape。若暂时取不到原生权重，先做第 3–4 课手算与第 8 课合成练习，真实模型的各项验收留空。

```zsh
cd "$MM_REPO"                                               # 确保 out 在 MiniMind 仓库内
hf download jingyaogong/minimind-3-pytorch full_sft_768.pth --local-dir out  # 下载指定的原生 Dense SFT 权重
shasum -a 256 out/full_sft_768.pth                         # 记录下载文件的 SHA256，便于复现
```

若当前环境没有 `hf` 命令，用同环境执行下面这一条代替下载行。`repo_id` 是官方权重页，`filename` 指只下载一个文件，`local_dir` 是本地目录。

```zsh
python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id="jingyaogong/minimind-3-pytorch", filename="full_sft_768.pth", local_dir="out"))' # 用现有 HF Python 接口下载
```

## 第 3–4 课 真实模型的四回答采样和第一次策略更新

### Pretrain、SFT、LoRA、DPO、RLAIF 各管什么

用三个问题区分这些名字。**学习信号是谁给的？训练数据是固定的还是由当前策略采样？到底更新哪些参数？**

| 名词 | 对应的学习信号或改变 | 到哪里读、做到什么程度 |
| --- | --- | --- |
| **Pretrain / SFT** | 都能用 next-token CE。预训练在文本上预测后续 token。MiniMind SFT 对对话的 assistant 目标位置算 loss。 | 看本地 [数据集](dataset/lm_dataset.py) 的 `PretrainDataset`、`SFTDataset`，画同一样本的输入和目标位置。随后跑本课 `sft`。 |
| **LoRA** | 冻结底座矩阵 \(W\)，学习低秩增量 \(W'=W+(\alpha/r)BA\)。若原矩阵 \(d_{\rm out}\times d_{\rm in}\)，适配器有 \(r(d_{\rm in}+d_{\rm out})\) 个参数。损失仍由 SFT 等训练任务决定。 | 看 [LoRA 论文](https://arxiv.org/abs/2106.09685) 的低秩更新图、[本地模块](model/model_lora.py) 和 [训练脚本](trainer/train_lora.py)。手算 \(768\times768,r=16\) 得 24,576 个参数，解释本地为什么令 B 初始为零。 |
| **RLHF / RLAIF** | 区别先看反馈来源。人类比较可作为 RLHF 的偏好来源，AI 评审给的偏好可用于狭义 RLAIF。偏好可先训出奖励模型，随后让策略在线采样和更新。 | 读 [Constitutional AI](https://arxiv.org/abs/2212.08073) 的 AI 反馈流程，找 [本地奖励模型包装器](trainer/trainer_utils.py) 和 [GRPO 奖励函数](trainer/train_grpo.py)。指出原仓奖励模型分数与长度等规则分别在哪里加入。 |
| **RLVR** | 奖励可由算术标准答案、测试或环境结果验算。四回答练习是这种 verifier 的最小原型。 | 先给同一题写正确、错误、格式不符三种候选，说明当前精确匹配如何处理它们。奖励的来源可以更换，GRPO/CISPO 的策略更新仍可以沿用。 |
| **DPO** | 给定同一 prompt 下的 `chosen / rejected`，直接学习偏好。成对数据可来自人或 AI；本地 DPO 训练读已有偏好对。 | 读 [DPO 论文](https://arxiv.org/abs/2305.18290) 的成对目标，接着看 [本地 `dpo_loss`](trainer/train_dpo.py)。用下方数字检查损失方向。 |
| **模型蒸馏** | 学习信号来自教师分布。常见离线软标签蒸馏最小化 \(T^2D_{\rm KL}(p_T\Vert q_T)\)，\(p_T,q_T\) 是老师和学生 logits 除以温度 \(T\) 后的 softmax。 | 读 [Hinton 等人的蒸馏论文](https://arxiv.org/abs/1503.02531) 的温度软标签和 [本地蒸馏实现](trainer/train_distillation.py)。之后接 [OPD/MOPD](#第-6-课-从-opd-到-mopd)，比较由谁生成轨迹、老师对哪一段状态打分。 |

RLAIF/RLVR 主要描述**反馈来源**，PPO、GRPO 和 CISPO 描述**如何更新策略**。仓库 README 用 RLAIF 作为一组 RL 例子的章节名，原版 `train_grpo.py` 合成了奖励模型分数和规则分数，课程脚本用精确匹配奖励。截图里的 SPO 以视频当时的版本为线索。当前本地能直接练的是 `train_ppo.py`，以及 `train_grpo.py` 里的 GRPO 和 CISPO。暂不把 SPO 当作本地必跑项。

DPO 的对照量是 \(\Delta=(\log\pi_\theta(y^+|x)-\log\pi_\theta(y^-|x))-(\log\pi_{\rm ref}(y^+|x)-\log\pi_{\rm ref}(y^-|x))\)，最小化 \(L=-\log\sigma(\beta\Delta)\)。MiniMind 先把有效 token 的 log-prob **求和**成回答级分数。手算例子中，固定参考模型的 chosen/rejected 差值为 0，当前策略也为 0 时，loss 为 \(\log 2\)。令当前策略差值变成 \(2\)、\(\beta=0.1\)，loss 约为 0.598。这样可以核对 `chosen`、`rejected` 是否在代码里取反。

```zsh
rg -n 'class (PretrainDataset|SFTDataset|DPODataset|RLAIFDataset)' dataset/lm_dataset.py # 对照四类样本进入训练前的结构
rg -n 'calculate_rewards|reward_model.get_score|loss_type|advantages' trainer/train_grpo.py # 分开观察评分和更新
rg -n 'def (dpo_loss|apply_lora|distillation_loss)' trainer/train_dpo.py model/model_lora.py trainer/train_distillation.py # 先定位入口，依本课次序阅读
```

- [ ] 四回答采样前先讲清楚这一轮的得分来自哪个 verifier，以及之后选择哪一种优化目标。跑通后再选做 DPO 或 LoRA。

### 先手算 PPO、GRPO 和 CISPO

| 量 | 在语言模型中是什么 |
| --- | --- |
| 状态 `s_t` | prompt 和此前生成的 token，工具任务还含当时可见的工具返回 |
| 动作 `a_t` | 第 t 个生成 token |
| 轨迹 `y` | 模型生成的动作序列及交互记录 |
| 奖励 `R_i` | 第 i 条回答的任务得分。本课用精确字符串匹配 |
| 当前策略 `πθ` | 正在被更新的模型 |
| 采样策略 `πroll` | 生成这批数据时的模型快照。样本固定后，其 log-prob 不参与当前梯度 |
| 参考策略 `πref` | 冻结的 SFT 基线，可用作 KL 约束。它可以和采样策略从同一权重起步，训练后角色会分离 |

**PPO** 用 critic 估计状态价值。记终止边界正确处理后的 TD 残差为 `δ_t=r_t+γV(s_{t+1})-V(s_t)`，GAE 通过 \(\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}\) 把后续残差信号传回来。真正终止的状态不做 value bootstrap。`γ` 是折扣率，`λ` 控制估计更偏向短步 bootstrap 还是更长回报。令 `ρ_t=exp(log πθ−log πroll)`，PPO 常用的最大化目标是
$$
J_{\rm clip}=\operatorname{mean}_t\min\big(\rho_t A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\big).
$$
源码对 loss 通常取负号再最小化。查看 [MiniMind PPO 的 actor/critic](trainer/train_ppo.py)。

读论文时只对照三个位置：PPO 的 clipped surrogate、DeepSeekMath 的组内奖励标准化、MiniMax-M1 的截断权重。然后回到当前脚本对照离散 token 的 mask、归约和实际裁剪上限。 [PPO 论文](https://arxiv.org/abs/1707.06347) · [DeepSeekMath / GRPO 论文](https://arxiv.org/abs/2402.03300) · [MiniMax-M1 / CISPO 论文](https://arxiv.org/abs/2506.13585)

**GRPO** 在同一 prompt 下采样 `G` 条回答，用组内表现代替训练一个 critic。MiniMind 的组标准差使用总体标准差，分母另加 `1e-4`：
$$
A_i=\frac{R_i-\bar R}{\operatorname{std}_{\rm population}(R)+10^{-4}}.
$$
四条得分 `[1,0,1,0]` 时，均值和标准差都是 0.5，优势约为 `[+1,-1,+1,-1]`。每条回答的优势广播到它的有效生成 token。四条全同分时，组内相对优势全是零。当前仓库 `train_grpo.py` 默认 `cispo`，要研究 PPO 式概率比裁剪分支需显式选择 `--loss_type grpo`。

**CISPO** 把上限截断后的概率比当常数权重，用它乘当前 log-prob：
$$
L_{\rm CISPO}=-\operatorname{mean}_{\rm mask}
\big[\operatorname{stopgrad}(\min(\rho_t,c))\,A_t\log\pi_\theta(a_t\mid s_t)\big].
$$
`c` 是上限。即使比值大于 `c`，仍可沿 log-prob 获得梯度。参考约束另算。本地使用的逐采样 token KL 估计形式是 `exp(d)-d-1`，其中 `d=log πref−log πθ`。若当前和参考一开始完全一致，这项值和梯度起步都是零；若已偏离参考，全同分只会令策略优势项消失，参考项仍可产生梯度。另需留意 AdamW 的权重衰减和已有动量也能产生参数位移。

**序列到 token。** `logits[:, :-1]` 和 `ids[:, 1:]` 一一对应，进行 `log_softmax` 再按真实 token ID 用 `gather` 取 log-prob。对 prompt 长度 `P`，第一个 completion token 的 log-prob 在移位后的第 `P-1` 列。保留首个 EOS，排除它之后的补位。`log-prob` 的形状是 `[G,R]`，`advantages[:,None]` 把每条回答的分数扩成可广播的 `[G,1]`。M4 对组内总 token 归约，本地脚本先每条回答取均值，再按回答平均。10 和 100 个 token 的两条回答，前者总权重各是 `10/110` 和 `100/110`，后者各是 `1/2`。这些细节在 [本地 GRPO/CISPO](trainer/train_grpo.py) 和 [M4 CISPO](https://www.minimax.io/blog/forge-v2) 里都能找到。

### 第 3 课先把一个 token 的账算清

设 prompt 有 3 个 ID，回答为 A、EOS，批处理又补了一个 EOS。下表每列是同一位置。看第 2 列（从 0 起），它的输入仍然属于 prompt，但输出预测 A，所以这一列的 logits 必须保留。

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 输入 | P0 | P1 | P2 | A | EOS | 补位 |
| 此处 logits 预测 | P1 | P2 | A | EOS | 补位 | 无 |
| 用于回答损失 | 否 | 否 | 是 | 是 | 否 | 否 |

若某位置的词表只有三项，logits 为 $(0,\log 2,0)$，先指数化得 $(1,2,1)$，再归一化得 $(1/4,1/2,1/4)$。实际生成 ID 1，其 log-prob 为 $-\log 2$。监督交叉熵 $L=-z_y+\log\sum_j e^{z_j}$，对每个 logit 的导数是 $p_j-\mathbf{1}[j=y]$。所以只 gather 一个 ID，其他 logit 也会有梯度。

```zsh
python - <<'PY'                                            # 先写下你预期的三个梯度再运行
import math, torch
z = torch.tensor([[[0., math.log(2), 0.]]], requires_grad=True)  # [批,位置,词表]
target = torch.tensor([[[1]]])                             # gather 的索引为整数
lp = z.log_softmax(-1).gather(-1, target).squeeze(-1)      # 只压掉词表轴
(-lp.mean()).backward()                                    # 对负对数似然求导
print(lp.item(), z.grad.tolist())                          # 约 -0.693 和 [0.25,-0.5,0.25]
ids = torch.tensor([[8,2,2],[4,5,6]])                      # 本例指定 EOS=2，第二条到上限仍未结束
end = ids.eq(2).long()
print((end.cumsum(1)-end).eq(0).int())                     # 当前位置之前没有 EOS 才保留，110 和 111
PY
```

把监督项改成 $-A\log p_y$，梯度就乘上 A。A 为负时会降低选中动作的相对倾向。真实网络共享参数，其他位置也会改变，不能要求每条回答更新后都严格按这个方向变化。

### 第 4 课用三个数值反例检查更新

1. **优势均值为零，为什么还能学？** 同一题两种动作概率为 $p,1-p$，各采到一次，优势固定为 +1、−1。令 $p=\sigma(z)$，固定采样时 $p_{old}=0.5$。未裁剪区域 $L=-[2p-2(1-p)]/2=1-2p$。在 $z=0$，loss 是 0，但导数 $-2p(1-p)=-0.5$。全同分时才是每个优势都为 0。检查梯度时看范数和每项，单看均值会误判。
2. **PPO 的 critic 在做什么？** 两步奖励 $[0,1]$，价值 $[0.2,0.6,0]$，终止价值为零，取 $\gamma=1,\lambda=0.5$。两个 TD 残差都是 0.4。倒推 $A_1=0.4,A_0=0.4+0.5\times0.4=0.6$。价值回归目标 $A+V=[0.8,1.0]$，常用平方损失 $\frac12(V_\phi-\mathrm{stopgrad}(A+V_{old}))^2$。查本地代码何时构造 returns、何时标准化优势，不能颠倒。
3. **第一次为何分不出两种裁剪？** 固定采样 logp，设当前 logp 是变量 $u$。当 $A>0,\rho>1.2$，GRPO 的有利方向被截断，CISPO 仍保留 $-A\min(\rho,c)$ 的导数。负优势要看另一边。用下列程序免去第二轮模型训练。

```zsh
git grep -nE 'delta =|lastgaelam|returns =|adv_var|value_loss' -- trainer/train_ppo.py # 逆序递推与价值目标
git grep -nE 'grouped_rewards|completion_mask|ratio =|epsilon_high|policy_loss =' -- trainer/train_grpo.py # 定位组、时间轴和归约
python - <<'PY'                                            # 三个独立标量，比较 dL/d当前logp
import math, torch
for r, a in [(1.,1.), (3.,1.), (0.5,-1.)]:
    old = math.log(0.2)                                    # 采样概率固定
    u = torch.tensor(math.log(0.2*r), requires_grad=True)  # 当前概率分别为 .2、.6、.1
    ratio = (u-old).exp()
    g = -torch.minimum(ratio*a, ratio.clamp(.8,1.2)*a)
    c = -ratio.clamp(max=2.).detach()*a*u                  # 截断系数不参与求导
    print(r, a, torch.autograd.grad(g,u)[0].item(), torch.autograd.grad(c,u)[0].item())
u = torch.tensor(math.log(.4), requires_grad=True)         # 全同分，当前模型已经偏离参考
d = math.log(.2)-u                                         # 参考概率 .2
kl = torch.expm1(d)-d                                      # 单个采样位置的估计量
print("KL估计、导数", kl.item(), torch.autograd.grad(kl,u)[0].item())
PY
```

预期梯度对依次为 $(-1,-1),(0,-2),(0,0.5)$，最后 KL 估计约 0.193，导数 0.5。最后一项补足了真实脚本只从相同权重起步的局限。它展示一个采样位置的贡献，完整 KL 要在分布上取期望。

| 参数 | 下方教学脚本 | 本地 trainer/train_grpo.py（44800b0） | 对照时注意 |
|---|---|---|---|
| 损失选择 | `--loss grpo` 默认 | `--loss_type cispo` 默认 | 两个入口参数名不同 |
| GRPO 半宽 | 0.2 | `--epsilon 0.2` | 只限制特定优势方向 |
| CISPO 上界 | 2 | `--epsilon_high 5.0` | 上界直接作用于比值 |
| KL 系数 | 0.02 | `--beta 0.1` | 和 DPO 温度、优化器动量分别理解 |
| 奖励 | 精确匹配 | 评分模型加规则 | 两套 reward 不能直接比数值 |

### 保存实验脚本

下面是教案专用脚本，加载真实 MiniMind-3 Dense SFT。`inspect`、`sft`、`kv`、`rollout`、`update` 每次从同一权重开始，更新只留在该进程。算术任务的 verifier 是本地函数，原仓 `train_grpo.py` 则用额外的奖励模型。课程里的 `update` 是一步教学实验。

```zsh
cat > "$MM_LAB/step_lab.py" <<'PY'                           # 把以下代码保存到仓库外
import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["inspect", "sft", "kv", "rollout", "update"])
parser.add_argument("--loss", choices=["grpo", "cispo"], default="grpo")
parser.add_argument("--question", default="17+25")
parser.add_argument("--answer", default="42")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--batch", type=Path)  # rollout 写入，update 只读
parser.add_argument("--all-tie", action="store_true")
args = parser.parse_args()

torch.manual_seed(args.seed)
repo = Path(os.environ["MM_REPO"])
tok = AutoTokenizer.from_pretrained(repo / "model")  # 使用本仓库匹配的 tokenizer
model = MiniMindForCausalLM(MiniMindConfig())
weights = torch.load(repo / "out/full_sft_768.pth", map_location="cpu", weights_only=True)
model.load_state_dict(weights, strict=True)            # 架构或版本不匹配就报错
model.eval()                                          # 固定 dropout，仍可显式反向

prompt = tok.apply_chat_template(
    [{"role": "user", "content": f"只输出 {args.question} 的数字结果。"}],
    tokenize=False, add_generation_prompt=True, open_thinking=False,
)
ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
prompt_len = ids.shape[1]
eos = tok.eos_token_id
assert eos is not None
answer_ids = tok(args.answer, add_special_tokens=False, return_tensors="pt").input_ids


def selected_logp(sequence):
    # 位置 t 的 logit 给位置 t+1 打分，取真实出现的 token。
    logits = model(sequence).logits[:, :-1, :].float()
    targets = sequence[:, 1:, None]
    return F.log_softmax(logits, dim=-1).gather(-1, targets).squeeze(-1)


def completion_mean(logp, mask):
    # 每条回答内平均，再按回答平均。此处批内每条至少有一个有效 token。
    return ((logp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()


if args.mode == "inspect":
    with torch.no_grad():
        logits = model(ids).logits
        probs, top_ids = logits[0, -1].float().softmax(-1).topk(5)
    print("prompt IDs:", ids[0].tolist(), "logits shape:", tuple(logits.shape))
    print([(tok.decode([int(i)]), round(float(p), 5)) for p, i in zip(probs, top_ids)])

elif args.mode == "sft":
    sequence = torch.cat([ids, answer_ids, ids.new_tensor([[eos]])], dim=1)
    labels = sequence.clone()
    labels[:, :prompt_len] = -100                    # prompt 无监督，首个答案 token 保留
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    loss = model(sequence, labels=labels).loss       # 模型内部做 next-token 移位
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
        print("SFT loss 前/后:", loss.item(), model(sequence, labels=labels).loss.item())
    print("裁剪前梯度范数:", grad.item(), "每步监督 token 数:", labels.ne(-100).sum().item())

elif args.mode == "kv":
    # 固定续写内容。比较相同前缀的最后一位 logits，避免采样差异。
    with torch.no_grad():
        prefill = model(ids, use_cache=True)
        cache = prefill.past_key_values
        prefix = ids
        first_k, first_v = cache[0]
        print("首层 K/V shape:", tuple(first_k.shape), tuple(first_v.shape))
        print("总 KV 张量字节:", sum(t.numel() * t.element_size() for pair in cache for t in pair))
        for token in answer_ids.split(1, dim=1):
            prefix = torch.cat([prefix, token], dim=1)
            cached = model(token, past_key_values=cache, use_cache=True)
            cache = cached.past_key_values
            expected = model(prefix).logits[:, -1]
            torch.testing.assert_close(cached.logits[:, -1], expected, atol=1e-4, rtol=1e-4)
            print("缓存长度:", cache[0][0].shape[1], "max error:", (cached.logits[:, -1] - expected).abs().max().item())

else:
    if args.batch is None:
        parser.error("rollout 和 update 需要 --batch 指定同一个文件")
    if args.mode == "rollout":
        # 关闭 top-k/top-p 截断，温度用 1。重算的原始 log-prob 对应采样分布。
        start = time.perf_counter()
        with torch.no_grad():
            sequence = model.generate(
                ids, max_new_tokens=12, temperature=1.0, top_k=0, top_p=1.0,
                do_sample=True, num_return_sequences=4, eos_token_id=eos,
            ).clone()
            old_logp = selected_logp(sequence)[:, prompt_len - 1:].detach()
        print("采样和打分前向用时/秒:", round(time.perf_counter() - start, 3))

        with args.batch.open("xb") as out:  # 文件已存在就停止，换新目录再采样
            torch.save(dict(sequence=sequence, old=old_logp, answer=args.answer,
                            question=args.question, seed=args.seed, eos=eos), out)
    else:
        batch = torch.load(args.batch, map_location="cpu", weights_only=True)
        if (batch["question"], batch["answer"], batch["seed"], batch["eos"]) != (
                args.question, args.answer, args.seed, eos):
            parser.error("题目、答案、种子或 EOS 与采样记录不一致")
        sequence, old_logp = batch["sequence"], batch["old"]
        torch.testing.assert_close(sequence[:, :prompt_len], ids.expand(4, -1))
    ref_logp = old_logp.clone()  # 只在本实验的同一起点单步更新中成立

    completion = sequence[:, prompt_len:]
    eos_count = completion.eq(eos).long().cumsum(dim=1)
    mask = eos_count.sub(completion.eq(eos).long()).eq(0)  # 包含首个 EOS，其后排除
    print("每行首个 EOS 以内的有效位", mask.int().tolist())
    responses = [tok.decode(row[valid], skip_special_tokens=True) for row, valid in zip(completion, mask)]
    rewards = torch.tensor([float(text.strip() == args.answer) for text in responses])
    if args.all_tie:
        rewards.zero_()  # 用相同轨迹验证组内全同分的边界
    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)
    for row, valid, response, reward, advantage in zip(completion, mask, responses, rewards, advantages):
        print(row[valid].tolist(), repr(response), f"reward={reward.item():g}", f"A={advantage.item():.4f}")

    if args.mode == "update":
        if not args.all_tie and rewards.unique().numel() == 1:
            raise SystemExit("自然同分，保留记录。换题采样或用 --all-tie 做零梯度对照")
        current = selected_logp(sequence)[:, prompt_len - 1:]
        torch.testing.assert_close(current.detach(), old_logp, atol=1e-5, rtol=1e-5)  # 核验初始策略
        ratio = (current - old_logp).exp()
        print("初始 ratio 与 1 最大差:", (ratio - 1).abs().max().item())
        if args.loss == "grpo":
            gain = torch.minimum(ratio * advantages[:, None], ratio.clamp(0.8, 1.2) * advantages[:, None])
        else:
            gain = ratio.clamp(max=2.0).detach() * advantages[:, None] * current
        difference = ref_logp - current
        kl = completion_mean(torch.expm1(difference) - difference, mask)
        policy_loss = -completion_mean(gain, mask)
        loss = policy_loss + 0.02 * kl
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            updated = selected_logp(sequence)[:, prompt_len - 1:]
        for i, valid in enumerate(mask):
            print("回答", i, "每行依次为 ID、旧策略、参考、更新后、更新后比值")
            for j in valid.nonzero(as_tuple=True)[0].tolist():  # 跳过首个 EOS 后的填充
                print(int(completion[i,j]), old_logp[i,j].item(), ref_logp[i,j].item(),
                      updated[i,j].item(), (updated[i,j]-old_logp[i,j]).exp().item())
        print("策略 loss / KL / 裁剪前梯度范数:", policy_loss.item(), kl.item(), grad.item())
        print("每条回答有效 token 平均 log-prob 变化:", ((updated - old_logp) * mask).sum(1).div(mask.sum(1)).tolist())
PY
```

### 把脚本分四次读完

| 阶段 | 先找哪几行 | 停下来回答 |
|---|---|---|
| 读入 | argparse → torch.load → load_state_dict | mode 是位置参数，--seed 控制随机数，strict=True 检查键，map_location 指定 CPU。为什么换 HF 目录无法直接当作该 pth？ |
| 输入 | apply_chat_template → ids → prompt_len | 模板已含控制符，add_special_tokens=False 避免再加一遍。用模板后实际长度代替字符数 |
| 采样 | generate → selected_logp → mask | num_return_sequences=4 复制同一题，12 是新增上限。温度 1、top_k 0 和 top_p 1 保持原分布，便于重算 |
| 更新 | old_logp → gain → backward → step | no_grad 不建图，eval 只改变 dropout 等行为。为什么 current 必须在 no_grad 外重算？ |

先在第 2 课执行下方五条命令。保存脚本的 cat 命令会覆盖同名文件，修改过脚本就先备份。每条命令启动一个新进程，sft 不会改写磁盘权重。

```zsh
test -s "$MM_REPO/out/full_sft_768.pth" && echo "权重文件非空"  # 没输出先检查下载路径
python -m py_compile "$MM_LAB/step_lab.py"                    # 只检查语法，不加载模型
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" inspect    # 记录输入长度 P，预期 logits 为 [1,P,6400]
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" sft        # 记录正确答案加 EOS 的监督位置数和 loss
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" kv         # 提前做第 5 课的缓存正确性对照，后面不用重复
```

第 3 课用同一个参数数组保存一次采样条件。第 4 课只在有不同得分时把它当有效学习组。换题要同时换标准答案，换窗口先按第 1 课恢复环境变量。`batch.pt` 保存四行完整 token ID 和采样时的 log-prob。日志存在仓库外，tee 同时打印和保存输出。

```zsh
setopt pipefail                                             # 让 Python 失败反映到管道退出状态
trial=(--question '17+25' --answer '42' --seed 42)           # zsh 数组保留每个参数的边界
run_dir=$(mktemp -d "$MM_LAB/trial.XXXXXX")                 # 每组独立目录，避免覆盖之前的记录
printf '%s\n' "${trial[@]}" > "$run_dir/args.txt"             # 每行保存一个参数或值
echo "$run_dir"                                             # 记下目录，方便下次继续
trial+=(--batch "$run_dir/batch.pt")                        # 后面两种损失共用此文件
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" rollout "${trial[@]}" | tee "$run_dir/rollout.txt" # 先看四个奖励
```

若全为 0，先查 repr 里有没有解释、换行或截断，核对标准答案。若全为 1，保留为同分对照，再尝试难一点的题。连续三组同分就先完成上面的标量反例，把真实混合组留作待办。不要按候选编号伪造真实奖励。

### 第 4 课回放同一批回答

换终端时把 `run_dir` 设为刚才记录的目录。第一行从文件重建参数，无需再次采样。前两条更新命令仅用于混合得分组。自然同分可跳到 `--all-tie`。换题时执行最后一行，再从第 3 课创建新目录那行继续。

```zsh
trial=("${(@f)$(cat "$run_dir/args.txt")}" --batch "$run_dir/batch.pt") # zsh 按换行恢复参数
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" update "${trial[@]}" --loss grpo | tee "$run_dir/grpo.txt" # 只做一步
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" update "${trial[@]}" --loss cispo | tee "$run_dir/cispo.txt" # 只换损失
grep 'reward=' "$run_dir/"*.txt                             # 逐行核对 ID 和奖励，相同种子也要验样本
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" update "${trial[@]}" --loss cispo --all-tie | tee "$run_dir/tie.txt" # 同样输入，强制所有奖励为 0
trial=(--question '1+1' --answer '2' --seed 7)              # 选做，换题与种子，后续从创建 run_dir 那行继续
```

同分对照中，优势全为零，初始参考和当前策略相同，KL 项的一阶梯度也为零。这里优化器没有历史动量，权重衰减为零，预期梯度范数和 log-prob 变化均接近零。若参考策略已不同，单凭同分无法推出总梯度为零。

**对照注意。** 首步采样策略等于当前策略，初始 ratio 约为 1。PPO 式目标和 CISPO 的策略梯度此时可以相同，但 loss 数值定义不同。要看裁剪差异，用同一批 rollout 再算一次更新后的 ratio，或者另做下面的手算。令 `A=1`、`ρ=3`，GRPO 上界 `1.2`，CISPO 上界 `2`。前者进入常数裁剪分支，后者仍用截断为 2 的系数乘 `log πθ`。一次更新仅证明损失与梯度链路，不能据此判断哪个方法更好。

- [ ] 把一次采样填成表格，包含文本、token ID、奖励、有效长度和优势。
- [ ] 对齐 `old_logp`、`ref_logp`、当前 log-prob 三者，记录初始 ratio 和首个 EOS 是否保留。
- [ ] 找到混合得分组，记录更新前后的 log-prob 和梯度范数。再对照全同分组。
- [ ] 对照 [仓库 rollout](trainer/rollout_engine.py)、[GRPO/CISPO](trainer/train_grpo.py) 与 [PPO](trainer/train_ppo.py)，指出教学脚本与原版在奖励、采样和训练规模上的差异。

**下一步**　第一轮已完成 kv 对齐。直接进入第 8 课，保留本次四回答记录，用它对照八条候选轨迹。

## 第 8 课 从回答采样到驾驶选轨

| 对照项 | MiniMind | 01 / ReCogDrive |
| --- | --- | --- |
| 状态 | prompt、生成前缀、工具观察 | 当前场景、视觉/车辆状态、扩散去噪阶段 |
| 候选 | 同一 prompt 的多个回答 | 同一场景的多条采样轨迹 |
| 分数 | 本课任务 verifier，或原版奖励模型与规则 | PDMS、可行性、偏好效用及独立评价 |
| 策略概率 | 离散生成 token 的 log-prob | 扩散链逐步的连续转移 log-prob，公开实现带近似 |
| 模型更新 | GRPO/CISPO 更新语言模型 | 同池重排只选轨。可选 DiffGRPO 更新规划器，公开版本用优势加权转移 log-prob 及参考模仿项 |
| 第一份证据 | 同批次的奖励、mask、梯度和更新记录 | Base IL 基线及同一候选池上的通用/偏好选轨对照 |

先把可迁移的方法带过去：按生成、评分、反向分别计时；统一场景和随机噪声做对照；记录模型版本；保留全同分或全部候选不合格的样本。01 的条件 SFT、RL 按 [阶段 4 的继续条件](#阶段-4关掉-gpu在-mac-上核实偏好差异) 决定是否开启。 [ReCogDrive 公开 DiffGRPO 实现](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_diffusion_planner.py#L744-L806)

### 用 8 条手造轨迹检查重排边界

先锁定同一场景、同一份候选 ID 和可行性标记。令 $F$ 为可行集合，$b_i$ 为通用分，$u_i$ 为偏好分。通用选择 $i_0=\arg\max_{i\in F} b_i$，偏好选择 $i_1=\arg\max_{i\in F}(b_i+\lambda u_i)$。两项要先约定尺度。这里用合成分数检查程序逻辑，实际项目按 01 的指标和准入条件执行。

```zsh
python - <<'PY'                                            # 只用标准库，不需要驾驶数据集
base = [.90,.89,.86,.84,.80,.78,.76,.99]                 # 同一池的通用分
pref = [.10,.80,.40,.20,.30,.20,.10,1.]                  # 同序偏好分
ok = [True]*7 + [False]                                   # 最后一条分高但不可行
def choose(flags, w):
    valid = [i for i, allowed in enumerate(flags) if allowed]
    if not valid:
        return None                                        # 保留该场，继续处理下一场
    return max(valid, key=lambda i: (base[i]+w*pref[i], -i))  # 并列取较小 ID

pairs = [(choose(flags, 0.), choose(flags, .05)) for flags in (ok, [False]*8)]
assert pairs == [(0, 1), (None, None)]
usable = [(a, b) for a, b in pairs if a is not None and b is not None]
print("通用与偏好选择", pairs, "可选率", len(usable)/len(pairs))
print("可选场景换轨率", sum(a != b for a,b in usable)/len(usable) if usable else "NA")
PY
```

从 0 编号，应从 0 切到 1。通用分下降 0.01，偏好分升高 0.70。两条候选的临界权重为 $0.01/0.70$。第二场全部不可行。两场可选率 1/2，可选场景换轨率 1/1。没有 optimizer.step，模型生成分布未改变。真实留出集要报告可行率、改变选择的场景比例、通用分差和独立偏好评价，不能用重排本身加权后的分数证明用户更满意。

### 项目要证明什么

博士工作已有风险、舒适与效率特征、偏好学习和策略更新经验。重做时分两步回答问题。

1. **能否选得更好？** 固定 Base IL 和候选池，只改排序。看 B 相对 Aₖ 是否更常选中目标风格，同时检查普通驾驶指标。
2. **能否生成得更好？** 仅在需要训练时，比较相同采样预算下的单次命中率与整池覆盖率。若有真实驾驶员反馈，再检验少量反馈能否改善该驾驶员在未见场景中的盲评结果。

采用 **ReCogDrive Base IL** 作为共同起点。公开模型约为 2B 视觉语言模型（VLM）+ 35M 扩散规划器。IL 指模仿学习，RL 指强化学习。下载已训练的 VLM 与 IL 规划器，从其结果开始学习和微调；作者 RL 权重可作参照，但作者收益不算自己的贡献。[官方模型与权重](https://github.com/xiaomi-research/recogdrive#checkpoint)

首个交付冻结整个生成器。若随后进行 SFT，继续冻结 VLM，只更新规划器和新增的偏好条件模块。旧博士奖励迁移前核对特征、单位与适用场景，不能直接套旧系数。有真实驾驶员独立选择或干预并完成留出评价，才讨论“个体偏好适配”。只有人为舒适与效率权重时，称为“可控驾驶风格”。

眼动/DMS 若没有同步数据，暂不作模型输入。LoRA、OPD/MOPD、DPO、流匹配、DriveTransformer、RSI 和车端部署均不是本项目的前置任务；后面单列触发条件，避免再出现多套必做计划。

### 1：在本机学透五个原理，并做对应 demo

首轮 4 小时内先用上面的八条候选回答第三问和第五问。准备实际驾驶项目时再做去噪与偏好拟合，沿用 0A 的差分计算。

**一，策略为什么输出轨迹分布？** 令场景为 c、偏好为 z、未来轨迹为 τ，目标是学习条件分布，而非只记住一条固定走法：

$$
\pi_\theta(\tau\mid c,z),\qquad \tau=[(x_h,y_h,\psi_h)]_{h=1}^{H}.
$$

本机 demo：画沿同一弯道、减速时机不同的两条合成轨迹。给定时间间隔，用有限差分估算速度/加速度，分别计算进度和舒适代价。它用于理解单位与取舍，不冒充正式 NAVSIM 动力学/碰撞检查。

**二，扩散监督为什么有答案？** 用 k 表示去噪步，用 h 表示未来行驶时刻：

$$
x_k=\sqrt{\bar\alpha_k}x_0+\sqrt{1-\bar\alpha_k}\epsilon,\qquad
L_{\rm denoise}=\mathbb E\|\epsilon-\epsilon_\theta(x_k,k,c,z)\|_2^2.
$$

x₀ 是归一化干净轨迹，ε 是自己采样的噪声，因此标签已知。训练通常抽一个噪声步，生成时从随机初值反复去噪。当前 DDPM/DDIM 分支确实回归噪声；Flow 分支另有速度目标，不混为一谈。[DDPM](https://arxiv.org/abs/2006.11239)

本机 demo：几十到几百条二维合成轨迹，用小 MLP、CPU FP32 训练噪声预测器。先固定小批次观察 loss，再比较多个噪声步；扩展实现反向采样时与同一噪声日程配套。学到能指出噪声、标签、条件、时间嵌入、预测值和梯度即可；不在这里加载 2B VLM。z 是后面拟新增的条件，原 checkpoint 并未自动具有此接口。

**三，偏好为什么先用重排？** 统一“越大越好”的效用：

$$
U_z(c,\tau)=w_z^\top f(c,\tau),\qquad
\tau_z^*=\arg\max_{\tau\in\mathcal C_{\rm feasible}}\left[b(c,\tau)+\lambda U_z(c,\tau)\right].
$$

与 MiniMind 第 8 课一致，b 是通用分，U 是偏好附加分，f 含核验后的风险、舒适、效率特征。λ 取零得到 Aₖ，正值用于 B。先统一各分量的方向和尺度，检查重复计分。重排不更新模型；候选池没有喜欢的轨迹，调权重也变不出来。全部候选不合格时记失败，不只报告过滤后的成功。

本机 demo：固定 8 条合成候选，换两组权重，检查选择方向；再构造“停车最舒适”的反例。风险评价需要道路和周车信息，不能只凭自车轨迹就声称测出了碰撞风险。

**四，真实偏好怎样学？** 同场景 A 优于 B 时可采用 Bradley–Terry：

$$
P(A\succ B\mid c,z)=\sigma(U_z(c,A)-U_z(c,B)),\qquad
L_{\rm pref}=-\sum\log P(A\succ B\mid c,z).
$$

本机 demo：先用模拟选择检查损失，再用真实选择拟合低维权重；标准化统计只用训练数据。这里学习评分器，不是直接训练扩散策略。成对偏好不是专家轨迹；优选候选若作为 SFT 目标，标明是筛选得到的伪示范。[课程奖励模型章](https://rlhfbook.com/c/05-reward-models)

**五，哪些位置更新参数？** 重排无网络更新；SFT 的去噪损失更新规划器；RL 用候选评分构造策略梯度。分别画梯度通路。35M 规划头先全参训练，不预设 LoRA 必要；LoRA 改变可训练参数范围，不会提供奖励或监督。

### 每完成一课，保存一份实验记录

综合教案含个人路径、研究计划和本机配置。用文后的模板另写一份可分享的实验摘要，只提交选中的摘要。完整日志保留在 `$MM_LAB`。以下命令在你写完实验记录后按需执行。

```zsh
cd "$MM_REPO"                                              # 回到 MiniMind 根目录
git status --short --branch                                # 检查自己所在的分支
git diff -- NOTES_RL.md                                    # 在本地查看教案变化
mkdir -p study                                              # 为可分享的摘要建目录
nano study/rollout.md                                       # 填写脱敏后的方法、结果和局限，保存退出
git add -- study/rollout.md                                 # 只暂存摘要
git diff --cached -- study/rollout.md                       # 检查内容，确认没有私有数据
git commit --only -m "docs: record MiniMind rollout experiment" -- study/rollout.md # 只提交摘要
git log -1 --oneline                                       # 核对本地提交
```

**可选发布。** 先检查整个分支历史。若历史提交含个人笔记、路径或未公开材料，停在本地。

```zsh
git remote -v                                               # 确认 origin 指向自己的 fork
git log --oneline origin/master..HEAD                        # 复核随分支一起发布的提交
git push -u origin study/mini-rl                            # 推到自己的 fork，并设置分支跟踪
```

用自己的 fork 内的现有 PR 继续更新。若没有，创建 PR 时把 base 设为 `Jasmineyangyangyang/minimind:master`，把 compare 设为 `study/mini-rl`。

```zsh
gh auth status                                             # 检查终端 GitHub CLI 登录
gh pr list --repo Jasmineyangyangyang/minimind --head study/mini-rl # 检查自己的 fork 已有几条学习分支 PR
gh pr create --repo Jasmineyangyangyang/minimind --base master --head study/mini-rl --web # 仅在无现有 PR 时打开 fork 内的创建页面
```

### 运行记录模板

```text
Git commit / branch：
模型权重及 SHA256：
Python / Torch / 设备：
实验模式、prompt、种子、采样设置：
回答、token IDs、奖励、mask、优势：
旧策略 / 参考策略 / 更新后策略 log-prob：
梯度范数与参数更新前后：
耗时、失败例和当前结论：
```

## 第 9 课 从 MiniMind 到驾驶中的递归自我改进

**研究问题**　同样只能做三次实验，读过失败记录的系统，能否比固定顺序试参数的系统更快找到有效方案？如果能，它究竟改进了选轨、记忆、提案方法，还是改进了产生新方法的过程？

本课把 RSI 展开为 Recursive Self-Improvement。不同论文对递归的要求不同，阅读时先找「上轮改变了什么，改变后的哪一部分参与下一轮改进」。本课只讨论公开研究和离线实验，不推断任何公司的内部路线。

### RSI 专题验收

- [ ] **1 h**　从第 4 课画两轮流程图，逐轮标明谁提出改动、谁执行、谁评价、哪些内容留给下一轮。
- [ ] **5 h**　读第 9.2–9.3 节。用同一张表比较 autoresearch、DGM、DiLu 和 [DriveDreamer-RSI](https://arxiv.org/abs/2611.30671)。最后一项关注感知训练反馈如何改变下一轮数据构造，单列迁移到规划时还缺什么证据。
- [ ] **3 h**　跑第 9.4 节。先遮住结果手算，每组只试三个权重，冻结后再看留出集。再造两个偏好冲突的场景，解释为什么继续缩小权重区间也无解。固定的二分规则只演示反馈搜索。
- [ ] **3 h**　按第 9.5 节设计固定网格、固定反馈、仅记忆、可改提案者四组对照。锁定候选池、评价器、任务拆分和预算。记录提案规则的版本差异、修改来源、下一轮实际调用和未见任务成绩。人工写的规则标为人工基线，尚未运行的递归过程标为待验证。

### 9.1 从一次策略更新走到两层循环

先翻回第 4 课。假设 MiniMind 连续四条都答错，组内优势全为零。可以换一道更合适的题，也可以让另一个程序分析多组失败，决定下一轮采哪些题。前者改了一次输入，后者引入了一个负责安排练习的程序。再追问一句，谁能根据实验结果修改这个程序？

```text
内层任务    输入 x → 策略生成候选 → 打分 → 训练或选轨 → 测得性能
                                      ↓ 失败记录和改动效果
外层实验    读取历史 → 提出修改 → 按相同预算试验 → 独立验证 → 接受或拒绝
                ↑                                           │
                └── 下一轮使用保留下来的版本与经验 ──────────┘
```

把任务系统记作 $S_t$，提出改进的程序记作 $I_t$，已完成实验记作 $H_t$。下面是读代码用的抽象模型，各论文有各自实现。

$$
(\tilde S,\tilde I)=I_t(S_t,I_t,H_t),\qquad
(S_{t+1},I_{t+1})=\mathrm{Select}_{E_{dev}}((S_t,I_t),(\tilde S,\tilde I)).
$$

- 第 4 课的 GRPO 更新 $S$ 内的参数，训练代码固定。把这个动作做一千次仍然只说明策略在训练。
- 固定搜索器按反馈调整下一次超参数时，历史 $H$ 在变化。需要另外证明它有能力改变提案方法 $I$。
- 更强的递归证据是新版本改进了负责下一轮研究的工具、代码或策略，随后它亲自提出下一轮修改。再用**全新任务和相同预算**比较新旧提案者。一次任务分数上升无法单独证明这一点。
- 人可以预先定义任务、预算、允许编辑的部分和验收标准，程序自动试验。独立测试集 $E_{test}$ 不传给提案者，也不用于日常版本选择。若反复据此调参，它就变成了开发集。

**接 MiniMind 的小练习。** 第 4 课有日志后再运行。先分清「数字答错」「数字正确但格式错」「生成被截断」。仅凭解码文本不一定能判断截断，结合原始 ID、EOS 和生成上限核实。固定评分器，写一个只改变提问方式的提案，再用另留的算术题验证。不要把换种子碰巧答对写成模型学会了。

```zsh
ls -dt "$MM_LAB"/trial.*                                    # 列出第 4 课产生的目录，新目录在前
grep -n 'reward=' "$run_dir/rollout.txt"                    # 同一窗口使用第 4 课的 run_dir，逐条看失败样本
git grep -nE 'grouped_rewards|advantages =|optimizer.step' -- trainer/train_grpo.py # 哪几行只改变模型参数
```

新开窗口先按第 1 课恢复变量，用 `export run_dir="$MM_LAB/trial.实际后缀"` 指向你选择的记录。还没做出四回答时，下面的源码阅读和合成数据实验都可以独立进行。

### 9.2 像读 MiniMind 一样读三个 GitHub 项目

先读入口文件，画一次迭代。**Mac 上只下载源代码做静态阅读**。不用为本课配置 GPU、云模型密钥、Docker 或驾驶仿真环境。代码仓库是独立案例，不是同一套软件的依赖。

| 顺序 | 项目与论文 | 打开哪里，找什么 |
|---|---|---|
| ① 自动实验 | [karpathy/autoresearch](https://github.com/karpathy/autoresearch) | 先读 [program.md](https://github.com/karpathy/autoresearch/blob/master/program.md) 的研究指令，再对照 train.py 与 prepare.py。找谁能改训练程序、谁固定评估、何时保留一次变更。将 val_bpb 换成开发集选轨命中率时，优化方向也要换。 |
| ② 改进者也能变 | [jennyzzt/dgm](https://github.com/jennyzzt/dgm) · [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954) | 读 [DGM_outer.py](https://github.com/jennyzzt/dgm/blob/main/DGM_outer.py) 和 coding_agent.py。找父版本如何被选中、子版本如何被评测、哪些版本进档案。档案可以保留多条分支，不能简化成每轮只留下最高分。 |
| ③ 进入驾驶 | [PJLab-ADG/DiLu](https://github.com/PJLab-ADG/DiLu) · [DiLu: A Knowledge-Driven Approach to Autonomous Driving with Large Language Models](https://arxiv.org/abs/2309.16292) | 在 [run_dilu.py](https://github.com/PJLab-ADG/DiLu/blob/main/run_dilu.py) 追踪检索、决策、反思、写回。画出下一次相似场景能读到什么，检查是否需要修改模型权重。 |

```zsh
export MM_LAB="$HOME/minimind-rl-lab"                       # 沿用教案目录，避免在 MiniMind 仓库内嵌套 Git 仓库
export RSI_SRC="$MM_LAB/rsi-src"                           # 专门放三份教学源码
mkdir -p "$RSI_SRC"                                        # -p 会补齐父目录
git clone --depth 1 https://github.com/karpathy/autoresearch.git "$RSI_SRC/autoresearch" # 浅克隆当前版本，已有目录跳过此行
git clone --depth 1 https://github.com/jennyzzt/dgm.git "$RSI_SRC/dgm" # 只看代理如何改进自身
git clone --depth 1 https://github.com/PJLab-ADG/DiLu.git "$RSI_SRC/DiLu" # 只看驾驶反思和记忆
for project in autoresearch dgm DiLu; do
    git -C "$RSI_SRC/$project" log -1 --format='%H %s'     # -C 指定仓库，记下版本号和提交标题
done
git -C "$RSI_SRC/autoresearch" grep -niE 'val_bpb|keep|discard|prepare.py' -- program.md # -i 忽略大小写
git -C "$RSI_SRC/dgm" grep -nE 'choose_selfimproves|update_archive|filter_compiled' -- DGM_outer.py # 定义和调用都看
git -C "$RSI_SRC/DiLu" grep -nE 'retriveMemory|RA.reflection|addMemory|combineMemory' -- run_dilu.py # retriveMemory 沿用仓库拼写
sed -n '100,200p' "$RSI_SRC/DiLu/run_dilu.py"              # 看检索到写回之间的条件分支，版本变化时以 grep 为准
```

**检查理解**　把 DiLu 的经验库清空再比较，能隔离记忆的贡献。把 DGM 的提案代理固定为初始版、保留同样的历史与预算，能检查更换提案者是否有增益。两项消融回答不同的问题。

### 9.3 真正写明 RSI 的驾驶论文怎样读

读 [DriveDreamer-RSI: Recursive Self-Improvement of Driving Perception and Agentic Data Generation](https://arxiv.org/abs/2611.30671)。这是驾驶**感知与训练数据生成**研究。这里提供论文入口，未确认作者发布了可复现的官方代码。上面的 DiLu 是独立的开源教学案例。

1. **外层选择补什么。** 在当前感知模型上找薄弱项，针对薄弱项构造带标注视频，训练后重新找薄弱项。
2. **内层解决怎么生成。** 视觉语言代理观察场景、执行编辑、根据执行反馈修正生成过程。
3. **跨轮保留经验。** 区分「这段视频生成成功」和「用它训练后下游模型真的学得更好」。后者也要进入下一轮的数据构造建议。
4. **改写成规划研究问题。** 感知侧的薄弱类别可类比为规划侧经常选错的场景类型。把生成视频换成挑选开发场景、提出选轨特征或数据采样方案。感知指标 mAP、NDS 无法直接回答规划是否更舒适、驾驶员是否更偏好某条轨迹。下文是迁移设计，不能当作论文结论。

### 9.4 Mac 实验，反馈能帮忙，也能让人误判

沿用第 8 课的同池原则。为方便手算，把 8 条候选简化为两个可行候选 A 和 B，二者通用分分别为 $1$ 和 $1-d$，偏好特征分别为 0 和 1。最大化 $b+\lambda u$，同分选 A，因此仅当 $\lambda>d$ 时选 B。每个场景另有一个预先给定的合成标签 $y$，表示希望选哪条。评价用命中率，不能拿 $b+\lambda u$ 自己给自己打分。

$$
H_D(\lambda)=\frac{1}{|D|}\sum_{s\in D}\mathbf{1}[\hat y_s(\lambda)=y_s].
$$

开发场景一要求 $\lambda>0.12$，场景二要求 $\lambda\leq0.18$。先画出能全对的区间。每种方法都只能评估 3 个权重。固定方法提前写好顺序，反馈方法用上次的误选方向缩小区间。两者都保留最早达到最高开发分的版本。下方文件放在新建临时目录，不覆盖之前的练习。

```zsh
export MM_LAB="$HOME/minimind-rl-lab"                       # 新窗口也可以独立做本节
mkdir -p "$MM_LAB"                                         # 确保实验根目录存在
lab9=$(mktemp -d "$MM_LAB/rsi.XXXXXX")                     # 为本次实验生成唯一目录
echo "$lab9"                                               # 保存路径，方便以后复查
cat > "$lab9/search.py" <<'PY'                             # 复制到结束标记 PY 为止
# 用百分数整数表示阈值和权重，15 表示 0.15，避免浮点边界误差
dev = [(12, "B"), (18, "A")]                               # 每行是阈值 d 和合成选择标签
def choose(w, d):
    return "B" if w > d else "A"                           # 可行候选固定，只更换排序权重

def evaluate(w, scenes):
    choices = [choose(w, d) for d, _ in scenes]
    hits = sum(c == y for c, (_, y) in zip(choices, scenes))
    return hits / len(scenes), choices

def search(mode):
    low, high = 0, 40                                      # 初始搜索区间 [0,0.40]
    best_score, best_w = -1, None
    for step in range(3):                                  # 两组开发评价次数相等
        w = [10, 20, 30][step] if mode == "fixed" else (low + high) // 2
        score, choices = evaluate(w, dev)
        print(mode, step + 1, w / 100, choices, score)
        if score > best_score:                             # 严格大于，同分保留较早版本
            best_score, best_w = score, w
        if mode == "feedback":
            # 只在本例单调、标签相容时适用。真实驾驶偏好可能相互冲突
            if any(c == "B" and y == "A" for c, (_, y) in zip(choices, dev)):
                high = w                                  # 太偏向 B，下一轮降低权重
            elif any(c == "A" and y == "B" for c, (_, y) in zip(choices, dev)):
                low = w                                   # 太偏向 A，下一轮提高权重
    return best_w, best_score

frozen = {mode: search(mode) for mode in ("fixed", "feedback")}
test = [(11, "A"), (14, "A")]                             # 两种方法选定版本后才评估
for mode, (w, score) in frozen.items():
    print("final", mode, "lambda", w/100, "dev", score, "test", evaluate(w, test)[0])
PY
python3 "$lab9/search.py" | tee "$lab9/result.txt"          # 只用标准库，保留每轮记录
grep '^final' "$lab9/result.txt"                           # 只看两个冻结版本的最终结果
```

| 方法 | 依次尝试 | 最终权重 | 开发命中率 | 留出命中率 |
|---|---|---:|---:|---:|
| fixed | 0.10 → 0.20 → 0.30 | 0.10 | 50% | 100% |
| feedback | 0.20 → 0.10 → 0.15 | 0.15 | 100% | 0% |

看第三次提案。反馈方法先发现过于偏向 B，再发现过于偏向 A，于是尝试两者之间的 0.15。人为构造的留出例恰好反转了排序。**这只能说明开发集胜出不保证泛化。** 两个场景无法估计真实驾驶效果，也不能证明固定搜索通常更好。这里的二分规则由人预写，程序只更新区间，没有改写提案方法。它是理解 RSI 的对照组。

### 9.5 从调权重走向改进提案者

接下来写实验设计，先不让程序自动修改或部署驾驶模型。把第 9.4 节的搜索器当作初版 $I_0$。下面是一条可验证的研究假设。

> 当不同场景需要相反的偏好权重时，能识别冲突并提出分组实验的提案者，能否在新任务上用更少评估次数找到有效选轨策略？

1. **造一个能推翻旧假设的反例。** 在另一组开发数据里放入「汇入，阈值 18，希望 B」和「跟车，阈值 12，希望 A」。全局权重需同时大于 0.18 且小于等于 0.12，无解。旧搜索器再试一百次也无法全对。
2. **区分改任务和改提案过程。** 人直接给出两套权重只改了 $S$。若提案者从失败记录中生成可复用的规则「先求可行区间交集，空集时才测试场景分组」，把这条规则写入下一版提案程序并记录差异，才有 $I_0\rightarrow I_1$ 的候选证据。分组字段必须在推理时可见，不能用真实偏好标签分组。
3. **让新版参与下一轮。** 以相同的工具、预算和初始历史，分别让 $I_0$ 和 $I_1$ 面对未见过的任务组。记录每轮假设、提案、调用次数、验证分、保留原因。再检查 $I_1$ 能否提出对自身有用的下一项修改，保存 $I_1\rightarrow I_2$ 的来源。若规则是人写的，只报告人工设计的对照。
4. **隔离递归带来的增量。** 比较固定网格、固定反馈搜索器、仅累积失败记忆、允许改进提案者四组。给同样的开发反馈与预算上限，记录实际耗时和模型调用成本。用多组新任务比较达到预设开发门槛所需次数、未达标比例以及最终独立测试分。测试结果只在全部版本冻结后揭晓。

| 迁移到 01 时锁定什么 | 具体记录 |
|---|---|
| 生成器和候选 | Base IL 权重、场景 ID、随机噪声、同池 K=8 的轨迹 ID、可行性。无可行候选单独计数 |
| 拆分 | 按 01 阶段 2 隔离训练、开发和留出数据，避免相邻帧跨集合。跨驾驶员与同驾驶员新场景分开报告 |
| 允许变化 | 先只改离线排序和提案方法。不得让提案者改评测器、读取留出标签或移除失败样本 |
| 验收 | 同时报通用指标差、偏好选择一致率、约束违反率、覆盖率和成本。只有合成标签时称为风格控制实验 |
| 下一步 | 先完成 [Base IL 与同池对照](#阶段-4关掉-gpu在-mac-上核实偏好差异)。确认候选覆盖和独立标签后再考虑 SFT 或 DiffGRPO |

- [ ] 从三个仓库各摘一个函数或文件名，写清楚它读什么、改什么、下一轮谁用它。
- [ ] 用第 9.4 节的日志说明一次开发集成功和一次泛化失败。
- [ ] 画出 $I_0\rightarrow I_1\rightarrow I_2$，标明哪些动作由人完成，哪些由程序提出。没有真实实验的箭头标「待验证」。
- [ ] 面试时能区分已经运行的合成对照、论文里的感知方法、自己提出的规划研究假设。

**完成第 9 课后**　回到推理、蒸馏和系统部分。已经做过 kv 的读者可直接去[精度与优化器](#不同数据精度怎么设计)。准备做真实驾驶实验时，进入[实施清单](#当前学习与实施顺序)。

## 第 5 课 推理、精度和优化器

### KV cache、prefill 和 decode

Prefill 整段读入 prompt，保存每层已经算好的 K/V。Decode 每步只输入新 token，用它的 Q 注意到历史 K 和 V。相同前缀下，更新后的模型权重、不同 RoPE 位置或不同可见性都会改变缓存适用性。标准完整前缀注意力里，开了 KV cache 仍要读取历史 K/V，与新 Q 计算注意力，解码每步依然会受上下文长度和内存带宽影响。

每层 K/V 同宽时，理论载荷字节数约为 `2 × 层数 × B × L × KV头数 × head_dim × 每元素字节数`。MiniMind 默认 8 层、4 个 KV 头、每头 96 维，在 `B=1, L=1024` 时，FP32 约 **24 MiB**，BF16 约 **12 MiB**，不计额外缓冲。

```zsh
PYTHONPATH="$MM_REPO" python "$MM_LAB/step_lab.py" kv        # 固定续写 token，比较缓存及完整前缀重算的 logits
rg -n 'past_len|start_pos|past_kv|repeat_kv' model/model_minimind.py # 定位原生缓存追加、RoPE 偏移和 GQA 扩展
```

扩展计时用同一个 prompt、同一生成步数和预热轮数。首 token 计入 prefill，后续 decode 单独记录。现有 `eval_llm.py` 给的是整段生成的平均速度。PyTorch 层下面是 **kernel**，也就是提交给设备执行的底层程序。一个注意力层可能涉及多个 kernel，也可以把多段操作融合，减少启动和中间数据读写。GPU 计时要考虑异步执行，Mac CPU 记录只用于同一环境的对照。进一步阅读见 [NVIDIA kernel 说明](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)。

读 [MiniMind 的 torch rollout](trainer/rollout_engine.py)。无梯度的 `generate` 用缓存加速采样，训练中对已采样回答重算带梯度的 log-prob 仍有自己的前向。策略权重更新后，旧策略算出的 K/V 不能直接交给新策略继续使用。

- [ ] 在自己的 `NOTES_RL.md` 记录测试对应的 commit、K/V shape、logits 最大差、对 rollout 的解释，选做测速时另记 prefill/decode 耗时。

跑完后可选读 [MiniMax M4 技术报告 §3.3.2](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)。从三个问题入手：长上下文为何让 KV 占用增长，MFlashKV 为何把完整历史 KV 放到 SSD，以及按稀疏注意力选择读取并与计算重叠时，怎么权衡容量、I/O 和延迟。第一轮做到能解释即可。

### YaRN：把训练时的位置规律扩展到长上下文

先完成上面的 RoPE 内积和 KV 正确性练习。训练见过的上下文长度是 \(L_0\)，想扩到 \(sL_0\)。**位置外推**直接沿用原角频率，让更大的位置数进入原公式。**位置插值**可理解为把位置 \(m\) 除以 \(s\)，等价于所有角频率 \(\omega_i\) 除以 \(s\)。插值可以把远位置压回原有范围，也会令近邻在所有通道上的相位差一起缩小。**YaRN** 按频带折中，尽量保留高频，更多压缩低频，中间做平滑过渡。简化的频率式是

$$
\omega'_i=\omega_i\big[(1-\gamma_i)+\gamma_i/s\big],
\qquad \gamma_i\in[0,1].
$$

这里 \(\gamma_i\) 小代表保留该频率，大代表更接近插值。完整 YaRN 还包含注意力尺度的设计。你这份 MiniMind 通过 `precompute_freqs_cis` 的 ramp 实现频率混合，`attention_factor` 默认 1.0。当前本地 `MiniMindConfig` 的开关默认关闭，原生加载分支支持 `--inference_rope_scaling`。它的帮助文本仍写「4倍」，但本地配置是 `factor=16`、原始位置基准 `2048`、表容量默认 `32768`。这些是实现配置，能生成位置表也仅说明位置编码能计算。真实长上下文检索与理解能力需要单独测试。你已跑过的 HF repo 加载分支从发布模型的配置加载，原生 CLI 开关不会替它改配置。

```zsh
rg -n 'inference_rope_scaling|beta_fast|beta_slow|inv_dim|ramp' model/model_minimind.py eval_llm.py # 核对本地开关和两段阈值
python - <<'PY'                                            # 只生成位置表，不加载权重或长文本
import torch
from model.model_minimind import MiniMindConfig, precompute_freqs_cis

cfg = MiniMindConfig(inference_rope_scaling=True)
end = 4096  # 超过原始基准 2048，以触发源码的 ramp 分支
_, sine_plain = precompute_freqs_cis(cfg.head_dim, end, cfg.rope_theta)
_, sine_yarn = precompute_freqs_cis(cfg.head_dim, end, cfg.rope_theta, cfg.rope_scaling)
for band in (0, cfg.head_dim // 4, cfg.head_dim // 2 - 1):
    # 位置 1 时用 arcsin 恢复角度，本配置角度在 [-pi/2, pi/2] 内。
    a = torch.asin(sine_plain[1, band]).item()
    b = torch.asin(sine_yarn[1, band]).item()
    print("band:", band, "原角频率:", a, "YaRN 角频率:", b, "变化比:", b / a)
PY
```

先读 YaRN 的 position interpolation、frequency correction 和 attention scaling，再预测实验第一组和最后一组的比值。后续有长上下文评估需求时，用相同 checkpoint、相同 token 长度和可定位目标内容，对照短长度与超过原窗口的检索结果，记录实际输入长度和内存。本课的验收是能解释「频率在哪改」以及「为何理论上可算与实际可用需要不同的证据」。 [YaRN 论文](https://arxiv.org/abs/2309.00071) · [YaRN 作者代码](https://github.com/jquesnelle/yarn) · [本地原生推理入口](eval_llm.py)

### 不同数据精度怎么设计

| 格式 | 指数／显式尾数 | 字节/元素 | 常见学习用途 |
| --- | --- | --- | --- |
| FP32 | 8／23 | 4 | 本课程的参考计算 |
| FP16 | 5／10 | 2 | 相比 BF16 在 1 附近更细，范围更窄 |
| BF16 | 8／7 | 2 | 指数范围接近 FP32，舍入间隔更粗 |
| FP8 | E4M3 或 E5M2 | 1 | 权重、激活或 KV 等目标张量的低精度路径 |
| FP4 | 取决于具体格式 | 0.5 原始载荷 | 常与块级缩放及专门的打包/算子组合 |

先区分三个问题：张量**怎么存**、算子**怎么乘**、乘积**怎么累加**。`autocast` 按算子选择计算 dtype。FP16 训练若担心小梯度下溢，可用 `GradScaler` 把 loss 放大再在更新前撤销缩放。量化用的缩放因子管理的是待量化张量的取值范围。两种缩放用途不同。

**QAT** 在训练前向暴露部署量化误差。**PTQ** 在已有模型上做训练后的量化，可能先用校准样本统计范围。简化表示为 `x̃ = s·Q(x/s)`。块级量化让每块自己的 `s` 适应各块的幅度。常见假量化训练会让前向使用量化后反解的值，反向可用直通估计器近似舍入的梯度，具体实现以相应训练框架为准。

M4 从 1M 上下文中训练开始做 QAT，延续到 SFT、RL。报告中的路由专家线性层用块级 FP4，注意力投影及共享专家线性层有 FP8 路径，主稀疏注意力的 Q/K/V 用 FP8 E4M3，索引器 Q/K 先块级 FP4 再反量化用 BF16 算分。线性层反向也有 BF16 GEMM。**投影权重的精度、注意力输入的精度、索引器的精度是不同的设计决策**。压缩索引后，可验收的除了重建误差，还有 **Top-K 选块重合率**。对接 [本课浮点与旋转实验](#minimind-补充练习浮点格式与混合精度) 和 [M4 技术报告 2.4.2](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)。

### MiniMind 补充练习：浮点格式与混合精度

接在 KV cache 的 FP32 正确性对照后。先用 CPU 看懂存储格式、舍入和误差，再读 MiniMind 的混合精度训练代码。01 继续在 Mac 用 FP32 做正确性对照，首次租卡时记录实际模型、激活和缓存的 dtype。FP8 部署留作扩展阅读。

#### 字节数、数值范围和精度

浮点数可以理解成二进制科学记数法。**符号位**决定正负，**指数位**决定数量级，**尾数位**决定同一数量级内数值分得有多细。下面的尾数位数指显式存储的位数，常规规格化数还有隐含的前导 1。

| 格式 | 符号 / 指数 / 尾数位 | 每元素 | 读数时的取舍 |
| --- | --- | --- | --- |
| FP32 | 1 / 8 / 23 | 4 字节 | 范围大、舍入较细，作为本练习的对照 |
| FP16 | 1 / 5 / 10 | 2 字节 | 在 1 附近比 BF16 分得更细，最大有限值是 65,504 |
| BF16 | 1 / 8 / 7 | 2 字节 | 正常数的指数范围接近 FP32，间隔更粗 |
| FP8 E4M3 / E5M2 | 1 / 4 / 3 或 1 / 5 / 2 | 1 字节 | E4M3 分得更细，E5M2 指数范围更大。缩放因子和元数据另计 |

例如在 1 上方，BF16 的下一个可表示数是 `1 + 2⁻⁷ = 1.0078125`，FP16 的是 `1 + 2⁻¹⁰ = 1.0009765625`。所以把 1.003 转成 BF16 会舍入到 1.0。遇到过大的值会溢出，遇到非常小的值可能舍入到零。范围和分辨率是两个独立问题。FP8 常先选一个缩放因子，把权重或激活映射到格式能覆盖的范围，再用相应的低精度算子处理。[PyTorch 浮点类型](https://docs.pytorch.org/docs/stable/tensor_attributes.html)

#### 存储精度、算子精度和累加精度

- **存储精度**是张量本身用什么 dtype 保存。相同 shape 的 KV 从 FP32 转为 BF16，张量载荷从每元素 4 字节降为 2 字节。运行进程的总内存还包括权重、临时张量和分配器开销。
- **算子精度**是执行矩阵乘、归一化等操作时使用什么 dtype。`autocast` 按设备和算子的规则选择精度。开启后，模型权重、输入和所有中间张量可以有不同 dtype，具体看代码或运行记录。
- **累加精度**是矩阵乘中很多乘积相加时采用的精度，取决于具体算子和后端。低精度输入可以配合更高精度累加，缓解求和误差。但如果参数或 KV 已在存储时被舍入，提高计算精度也无法还原原数。
- **混合精度训练**还要关注梯度。FP16 下很小的梯度可能下溢，`GradScaler` 先放大 loss 再反传，在参数更新前撤掉缩放。它处理的是反传数值范围，与 FP8 存储时选择的缩放因子用途不同。[PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)

#### CPU 实践：固定 FP32 计算，只改变存储格式

在已有 PyTorch 的独立环境里运行下面的代码。先观察小数舍入，再用 MiniMind 的布局模拟一层 KV cache。低精度写入后转回 FP32 才做注意力，因此输出差异来自 K/V 存储舍入。最后用二维旋转演示为什么转回 FP32 后逆旋转仍带误差。

```python
import math
import torch

formats = (torch.float32, torch.float16, torch.bfloat16)

print("1. 数值范围和舍入")
values = torch.tensor([1.0, 1.003, 1e-8, 1e5], dtype=torch.float32)
for dtype in formats:
    info = torch.finfo(dtype)
    stored = values.to(dtype)
    print(dtype, "max=", info.max, "eps=", info.eps, "读回=", stored.float().tolist())

print("\n2. KV 存储与注意力误差")
torch.manual_seed(0)
keys = torch.randn(1, 16, 2, 8, dtype=torch.float32)
values = torch.randn_like(keys)
query = torch.randn(1, 1, 2, 8, dtype=torch.float32)


def attend(query, keys, values):
    query = query.transpose(1, 2)    # [batch, head, 1, head_dim]
    keys = keys.transpose(1, 2)      # [batch, head, seq, head_dim]
    values = values.transpose(1, 2)
    scores = query @ keys.transpose(-1, -2) / math.sqrt(query.shape[-1])
    return scores.softmax(dim=-1) @ values


reference = attend(query, keys, values)
for dtype in formats:
    stored_k = keys.to(dtype)
    stored_v = values.to(dtype)
    cache_bytes = sum(t.numel() * t.element_size() for t in (stored_k, stored_v))
    result = attend(query, stored_k.float(), stored_v.float())
    error = (result - reference).abs().max().item()
    print(dtype, "KV 字节=", cache_bytes, "注意力最大绝对误差=", error)

print("\n3. 旋转、存储、逆旋转")
angle = math.pi / 4
cosine, sine = math.cos(angle), math.sin(angle)
rotation = torch.tensor([[cosine, -sine], [sine, cosine]], dtype=torch.float32)
original = torch.tensor([1.0, 0.001], dtype=torch.float32)
rotated = rotation @ original
for dtype in formats:
    restored = rotation.T @ rotated.to(dtype).float()
    small_error = abs((restored[1] - original[1]).item())
    relative_error = small_error / abs(original[1].item())
    print(dtype, "恢复坐标=", restored.tolist(), "小坐标相对误差=", relative_error)
```

先手算预期：每个 K/V 张量各有 `1 × 16 × 2 × 8 = 256` 个数，FP32 的 K+V 共 2,048 字节，FP16 和 BF16 共 1,024 字节。FP32 注意力对照的误差应为零，低精度结果看实际输出。旋转实验里，小坐标由两个相近的数相减得到，绝对误差即使很小，相对这个坐标也可能很大。这个二维算例演示舍入机制，M4 的实现细节和误差分析看报告 §2.1。[MiniMax M4 技术报告](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)

**从 KV 到驾驶特征缓存。** MiniMind 中先把 `keys`、`values` 换成真实 prefill 产生的首层 `past_key_values[0]`，对照 shape、字节和转回 FP32 的误差。若继续比较生成 logits，将各层缓存转回模型计算需要的 dtype，固定同一续写 token 再做一步 decode。读 [SFT](trainer/train_full_sft.py) 时找 `resolve_dtype`、`autocast_ctx`、`GradScaler`，读 [GRPO](trainer/train_grpo.py) 时追踪 forward、log-prob 和 loss 各自的 dtype。01 的特征缓存若以后改为低精度保存，使用固定场景和初始噪声比较规划器输出与评分，再看节省的字节和实际耗时。

- [ ] 能解释 BF16 和 FP16 的范围、精度取舍，记录三个 CPU 实验的输出、真实 KV 的 shape 与字节数，并指出训练代码里的存储、计算和梯度缩放分别发生在哪里。

### AdamW 和 Muon 怎么选

SGD 一步是 `W←W−ηg`。AdamW 追踪梯度的一阶矩和二阶矩，然后执行
$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad
W\leftarrow(1-\eta\lambda)W-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$
带帽表示偏差修正，`λ` 是解耦权重衰减。`ε` 提高分母的下限，所以当 `√v̂≪ε` 时，微小更新不会被自适应除法放大太多。在语言模型中，softmax 归一化也给许多未选 token 的 logit 带来小梯度。M4 的 AdamW ε 调参是连续阻尼的案例，合理范围依赖任务。

Muon 处理隐藏层二维矩阵的**动量更新**。把更新的 SVD 想成 `M=UΣVᵀ`，直觉是保留奇异向量，把活跃奇异值拉到相近尺度。实际用 Newton–Schulz 近似和更新尺度修正。M4 仍把 embedding、LM head、视觉编码器等交给 AdamW。M4 的 MOPD 对照下，Muon 动量从 0.95 调到 0.80 缓解了早期过冲。这是特定实验的结果。MiniMind 主线和 01 基线先用原来的 AdamW。比较优化器时，固定数据、初始化和评估，每种优化器分别调学习率，同时记录验证 loss、更新步数和墙钟时间。 [Muon 原始说明](https://kellerjordan.github.io/posts/muon/) · [M4 技术报告 2.3、6.3](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)

下面把**两种量化缩放**和**理想正交化**各做一个 CPU 对照。这里用对称的整数格点模拟低位舍入，真实 FP4 还有自己的非均匀浮点格点。

```zsh
python - <<'PY'                                            # 在当前 PyTorch 环境运行小张量实验
import torch

keys = torch.tensor([[0.91, 0.0], [0.90, 0.17], [0.89, 0.0], [0.0, 10.0]])
query = torch.tensor([1.0, 0.08])
baseline = keys @ query


def quantize_then_restore(values, scale):
    # 使用 [-7, 7] 的对称整数格点。clamp 保护全零块的分母。
    scale = scale.clamp_min(1e-8)
    return (values / scale).round().clamp(-7, 7) * scale


for label, scale in (
    ("global", keys.abs().max() / 7),
    ("per_row", keys.abs().amax(dim=1, keepdim=True) / 7),
):
    restored = quantize_then_restore(keys, scale)
    selected = (restored @ query).topk(2).indices.tolist()
    expected = baseline.topk(2).indices.tolist()
    print(label, "MAE:", (restored - keys).abs().mean().item(),
          "Top-K:", selected, "重合率:", len(set(selected) & set(expected)) / 2)

momentum = torch.tensor([[10.0, 0.0], [0.0, 0.1]])
u, singular, vh = torch.linalg.svd(momentum, full_matrices=False)
ideal = u @ vh  # 这个满秩例子的理想极分解因子，用来解释 Muon 的直觉
print("原奇异值:", singular.tolist(), "理想结果:", torch.linalg.svdvals(ideal).tolist())
PY
```

- [ ] 记录 KV 开关的 logits 是否对齐、缓存 shape 和字节数。
- [ ] 分别解释全局和分块缩放为何改变误差与 Top-K。并列得分的 Top-K 可能受 tie-break 影响，记录原分数。
- [ ] 用源码说清权重格式、前向 dtype、反向和 optimizer state 是哪些量。

## 第 6 课 从 OPD 到 MOPD

普通 token 监督可以取教师分布和学生分布的交叉熵，等价于降低 `D_KL(teacher ∥ student)` 加一个与学生无关的教师熵。**在策略蒸馏**先让学生访问状态，再让教师在学生实际看到的前缀上打分。在单状态的理想条件下，若动作从学生分布采样，期望 `E_student[log π_student−log π_teacher]` 是反向 KL。M4 使用的是带截断、按采样 token 计算的蒸馏信号，还带 CISPO 权重和异步采样，各细节会影响实际目标。

$$
A_t^{\rm dist}=\operatorname{clip}\big(
\log\pi_{\rm teacher}(a_t|s_t)-\log\pi_{\rm roll}(a_t|s_t),-c_-,c_+\big).
$$

教师对应任务领域，从学生生成的 **同一个位置、同一前缀、同一个 token** 取 log-prob。只回传采样 token 的分数，能把教师每个位置的通信从整词表向量缩到一个标量。冻结老师可以对已生成序列批量前向，不必重新与环境交互。**MOPD** 先把任务分给相应老师，再由同一个学生更新。它需要单独评估各领域，有些老师的风格或工具策略会冲突，长领域还可能因为有效 token 较多而占据更多训练权重。

**分阶段视野扩展**在前期同时缩短学生交互和教师评分的轨迹，先学高价值前缀，再延长到完整任务。长轨迹晚期可能离开老师熟悉的状态，给后段评分会更不可靠。把 horizon 理解为可执行的轮数或 token 预算，实验时另记实际长度，别把最终任务完成率和截断样本的模仿误差混为一谈。

```zsh
rg -n 'distill|kl_div|teacher' trainer/train_distillation.py # 查本地蒸馏入口及教师/学生变量
rg -n 'old_per_token_logps|ref_per_token_logps|advantages' trainer/train_grpo.py # 找可复用的采样 log-prob 对齐位置
python - <<'PY'                                            # 手算两类任务的逐 token 教师信号
examples = [
    ("数学", -0.3, -1.7),  # 教师 logp、学生采样 logp
    ("代码", -2.8, -1.1),
]
for domain, teacher_logp, rollout_logp in examples:
    gap = teacher_logp - rollout_logp
    advantage = min(max(gap, -1.0), 1.0)
    print(domain, "gap:", round(gap, 3), "clipped A:", advantage)
PY
```

- [ ] 把第 3 课的采样轨迹冻结，选一个兼容 tokenizer 的教师，对齐前缀与 token，用 `log_softmax + gather` 对这些位置打分。记录教师 checkpoint、上下文 mask、采样策略版本和截断前后 gap。
- [ ] 有两位能力互补的教师时，再试领域映射。至少记录每位教师负责的任务、token 比例和完整任务的留出结果。本地普通蒸馏入口可供读代码，不能据此推定仓库已实现 M4 的 MOPD 调度。

[MiniMax Forge V2.0，MOPD 与 staged horizon expansion](https://www.minimax.io/blog/forge-v2)

## 第 7 课 从一组 rollout 到规模化强化学习

规模化的核心是让更多算力持续变成**可靠且及时的训练样本**。单卡课程的闭环是「任务 → rollout → 环境评分 → backward/step → 新策略」。把这个闭环放大时，从下面四层逐步理解。

| 层面 | M4 设计 | 可以在 Mac 上验证什么 |
| --- | --- | --- |
| 任务供给 | **MSynth** 把任务做成 Query、World、Verifier，Mill 检查误判与漏洞 | 给一个算术或本地测试任务列出正确答案、错误答案和企图取巧的输入，验证评分方向 |
| 算法与训练组织 | **Scale-out** 从共同底座并行训练领域策略，**Scale-in** 用 MOPD 合到学生。28 个领域策略是独立模型，384 个路由专家是 MoE 层内部模块 | 一组回答先分清哪个信号来自环境奖励，哪个来自教师 log-prob。报告的约 21% 是领域 RL 与 MOPD 合计相对预训练算力 |
| 多轮执行与资源 | **AFlow** 承接工具、环境与会话，**Forge** 调度 rollout、评分和训练，用 checkpoint 服务管理权重版本与状态 | 给每条轨迹记录生成、执行、评分、更新耗时和策略版本，算 rollout 的最长等待 |
| 设备内与跨设备 | **Tree-MSA** 共享训练样本的相同前缀，分支只可见自身路径。**Fast MegaEngine** 用大 kernel 链、执行图和细粒度依赖减少解码中的等待 | 画出两条共享前缀的可见性 mask，解释共享处怎样正确累加梯度。记录哪些改动节约计算、显存或通信 |

**分清两种流程。** 多卡训练里的 DDP 给每卡一份模型，分不同数据并同步梯度。流水线把模型的层分到不同卡，前向传激活，反向传梯度。**气泡**是等数据或梯度就绪时的空闲时段。**1F1B** 稳态交替执行一个前向与一个反向，早点释放前向激活。基础 1F1B 与 GPipe 在均衡的简化模型下可有一样的气泡开销，交错版本再把每卡拆成多个虚拟阶段以争取更少等待，代价可能是更多通信。MiniMind 的 SFT/GRPO 可读 DDP 与梯度累积；Forge 的角色切换属于集群调度，Fast MegaEngine 属于解码路径。 [Megatron-LM 论文图 3–4](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/07/megatron_ptd.pdf#page=3)

**Forge 的角色切换有三种。** Rollout ↔ Trainer 在采样与反传之间分配资源，Prefill ↔ Decode 按当下推理需求重新分工，教师热切换复用同一批评分设备。报告的 5–10 秒特指其 Prefill/Decode 原地切换。EPD 是视觉编码、预填充、解码分工。半异步训练允许长轨迹继续推进，trainer 可以先处理已经可用的数据，同时要检查 `当前版本 − 采样版本`。这个差值太大时，采样分布和训练策略容易失配。

**推理优化怎么接回 KV cache。** MFlashKV 在 SSD 保存长上下文历史 KV，并让稀疏访问所需的读回和计算重叠。Fast MegaEngine 每层组织成注意力侧、前馈侧两个大 kernel；已准备好的数据可以按依赖提前消费。producer 搬权重和 KV，consumer 做矩阵乘加。专用 indexer 提前选出下一层需访问的块。小批量解码里这些优化能减少一轮轮的启动和等待，对 RL 来说对应更短的 rollout 长尾。**FPGA** 是可重配置的芯片。M4 报告用 FPGA 原型验证稀疏注意力电路。RTL 与 testbench 描述和检查电路行为，ASAP7 是物理设计所用工艺库。FPGA 实物验证、物理设计和流片分别是不同里程碑。硬件案例适合阅读，单卡教案的 RL 实验可以独立完成。

### CPU 调度手算

三个 rollout 完工分别用 2、4、12 秒。同步收齐要 12 秒，三个 worker 一共空闲 18 worker·秒。下面用简化的版本计数说明可用时间和新鲜度。生产训练是否允许提前更新，还受同 prompt 分组奖励、FIFO 规则和评估约束。

```zsh
python - <<'PY'                                            # 模拟长尾等待与样本版本滞后
completions = [(2, 0), (4, 0), (12, 0)]  # 每项是完成时间和采样版本
end = max(t for t, _ in completions)
print("同步完成:", end, "总空闲 worker·秒:", sum(end - t for t, _ in completions))
current_version = 0
for time, rollout_version in completions:
    lag = current_version - rollout_version
    accepted = lag <= 1                 # 例子里允许滞后一个更新步
    print("完成秒:", time, "版本滞后:", lag, "可用:", accepted)
    if accepted:
        current_version += 1
PY
```

- [ ] 把第 3 课耗时拆成生成、环境运行、评分、训练，至少记录一个长尾例子。
- [ ] 解释 Tree-MSA 的分支 mask、Forge 的版本滞后和 CISPO 中 `πroll` 的关系。
- [ ] 能指出代码里的 DDP、梯度累积，并画出两卡两段流水线的启动、稳态与排空。

[M4 技术报告 3、6、硬件案例](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) · [Forge V2.0](https://www.minimax.io/blog/forge-v2)

## ReCogDrive 项目实做

2026-12-01 重写，2026-12-05 根据项目审查修订，2026-12-17 补充 MiniMind 与 RSI 学习路线。本文是一份待实施的学习与实验计划。已有博士研究是基础，下面的新实验不能写成已有成果。模型原理、公式和代码可查 [03](../AVbase/03-自动驾驶架构______面试回答.md)，算法练习可查 [02](../AVbase/02-Coding______文远华为五天冲刺.md)。

**学习与执行顺序**：在 Mac 上跑小实验、读数据流 → 锁版本并准备小子集 → 首次租卡验证单场 Base IL、导出候选 → 回 Mac 做同池重排和留出评价 → 依据候选覆盖与条件标签决定是否做 SFT → 有明确增量问题时再做 DiffGRPO。

**首个可交付成果是“可复现的 Base IL 基线 + 同池候选重排对照”。** 保留官方单轨迹结果作参照，用同一组候选比较通用选轨与偏好选轨，并在留出场景上评价。即使重排收益很小，只要跑通协议、保留失败并说明候选覆盖，首个交付也成立。条件 SFT 与 DiffGRPO 分别有继续条件。

## 当前学习与实施顺序

场景数与时长是学习规模和预算建议，不是收敛保证。调试样本可以反复查看；开发集用于调参；最终测试集留到方案锁定后评价。

| 阶段 | 地点 | 具体任务 | 进入下一阶段的证据 |
| --- | --- | --- | --- |
| 0 | Mac | 独立环境、三阶段结构、数据字段和代码阅读 | 架构图、输入输出表、磁盘与下载方案 |
| 1 | Mac | 合成轨迹上的坐标、去噪损失、梯度和偏好评价练习 | 会解释第 8 课的五个问题，小模型 forward/backward 可运行 |
| 2 | Mac / 无 GPU 的远端准备环境 | 锁版本、定日志拆分、准备小数据和权重 | 首次租卡清单通过，文件位置与启动计划明确 |
| 3 | 第一次短租 GPU | 先跑通 1 场，再跑 16–32 场排错。通过后按拆分清单分别导出候选池 | 原始基线、候选表、资源实测。时间有余再验证一份特征缓存，导出后停 GPU |
| 4 | 回 Mac | 同池重排、候选覆盖、偏好标注和留出评价 | 首个交付，依据数据和评价决定是否继续 SFT |
| 5，可选 | 第二次短租 GPU | 核验 Base IL 初始化、极小样本排错、无 z / 有 z 的监督微调 | 标签可追溯、训练和推理的 z 通路一致、开发集有可验证的控制效果 |
| 6，随 SFT | Mac + 必要的短租评测 | 对照生成与重排、独立评价与成本核算 | 判断 SFT 是否带来增量，以及是否有值得做 RL 的具体问题 |
| 7，可选 | 第三次短租 GPU | 核对实际 DiffGRPO loss，比较通用与个体奖励 | 收益超过监督/重排，且退化与计算成本可接受 |

**租卡前按顺序核对。** 先看[本机边界](#我的电脑配置和本机工作的边界)，再检查[0A](#0a运行小实验所需的环境)、[0B](#0b先理解一条样本再理解模型) 和[阶段 1](#1在本机学透五个原理并做对应-demo)的记录。缺哪一项就补哪一项。准备好数据后先填预算表，再启动 GPU。

## 我的电脑配置和本机工作的边界

以下来自 2026-12-01 对当前电脑的实际查询。

| 项目 | 当前配置 | 对本项目的影响 |
| --- | --- | --- |
| 电脑 | MacBook Air，Apple M3 | 本机用于阅读、数学实验、小数据处理和结果分析 |
| CPU | 8 核，4 性能核 + 4 能效核 | 少量进程起步，不同时解压或加载大量场景 |
| GPU | Apple 集成 GPU，10 核，支持 Metal | 可尝试 PyTorch MPS，没有 NVIDIA CUDA |
| 内存 | 16 GB 统一内存 | CPU/GPU 共享，不是另有 16 GB 显存 |
| 磁盘 | 数据卷约 460 GiB，当前可用约 188 GiB | 首轮工作数据建议控制在 30 GiB 内，保留至少 50 GiB 余量；可用量会变化 |
| 系统 | macOS 27.2.1 | 原仓 Linux/CUDA 环境不能直接照搬 |
| 默认 Python | 当前终端是 Xcode Python 3.9.6，该解释器未检测到 NumPy/PyTorch | 不代表其他环境也没有；教学使用独立环境，不向系统 Python 混装依赖 |

**这台 Mac 可以完成理解原理和项目准备，但不能直接运行公开 ReCogDrive 的 CUDA 训练入口。** 源码显式初始化 NCCL、调用 CUDA，Agent 里有 `.cuda()`，VLM 默认启用 FlashAttention。有特征缓存也不会自动消除这些依赖。移植完整仓库到 MPS 是另一项工程，不作为当前项目的前提。[训练入口](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/planning/script/run_training_recogdrive.py) · [Agent](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_agent.py) · [VLM 加载](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_backbone.py)

| 工作 | 地点 | 何时租卡 |
| --- | --- | --- |
| 读课、读代码、推公式、画架构图 | Mac | 不租 |
| 小张量反向传播、合成轨迹去噪实验 | Mac CPU；兼容后再用 MPS | 不租 |
| 少量图像和轨迹可视化、拟合偏好权重 | Mac | 不租 |
| 对保存好的候选算简单特征、标注、重排 | Mac | 不租；完整 PDM 另在兼容环境运行 |
| 官方 2B VLM + IL 规划器推理、真实特征提取 | Linux + NVIDIA GPU | 第一次 |
| 原规划器监督微调 | Linux + NVIDIA GPU | 第二次 |
| 原规划器 DiffGRPO | Linux + NVIDIA GPU | 第三次，可选 |
| 完整 VLM 重训、多卡、CARLA、TensorRT | 独立扩展 | 目前不安排 |

## 阶段 0 到 2：第一次租卡前在 Mac 上做什么

阶段 0 和 1 已穿插在前面的课程中。核对 [0A 梯度记录](#0a运行小实验所需的环境)、[0B 架构图](#0b先理解一条样本再理解模型)和[阶段 1 合成轨迹练习](#1在本机学透五个原理并做对应-demo)，完成后从阶段 2 继续。

### 2：确定小数据、拆分和获取方式

查 [NAVSIM 数据说明](https://github.com/autonomousvision/navsim/blob/main/docs/install.md)及锁定版本的 split。官方有 mini 等下载入口，但 mini 仍需核实压缩、解压大小和传感器范围，不能理解成几 MB。使用 ReCogDrive 对应版本，不直接克隆最新 NAVSIM 替换底层。

第一轮从少量日志中取 1 个调试 token，再扩到 16–32 个调试场景。按日志/路线先分组，再登记调试、训练、开发、留出集合，核对日志和场景 token 无重叠。同一场景的全部候选和反馈跟随该场景划分。

- 调试集只查程序。训练集拟合偏好权重、特征归一化参数，后续也从这里取 SFT 和 RL 样本。手工给定权重可跳过拟合。
- 开发集选择超参数与门槛。留出集只做冻结后的评价。要验证同一人的适配，留出该人的新场景。要验证跨人泛化，额外按驾驶员隔离并单列结果。
- 若进入 SFT，可从 128 训练、64 开发、64 测试的学习规模起步。独立日志不足时缩小规模并记录局限。

留出候选可在第一次租卡时随开发候选一并导出，单独保存，锁定选择规则和指标后再看结果。需要对 SFT 做独立测试时，预留未用于重排评估的日志，或在查看留出结果前一次性锁定各方法。若留出样本缺失，先交付调试结果，待补评后再作独立结论。

至少区分：日志状态与未来轨迹、模型需要的图像、评价需要的地图/障碍物与 metric cache。记录 token、日志、集合、路径、字节数、标签来源。测试集可以先做文件检查，但不能据其效果调参。

不为 32 个场景先下载完整 trainval 或 TB 级缓存。源站若只能按大包下载，先核实是否支持选择性获取；不支持则用无 GPU 的远端机器解包、核算存储和流量。不能假设压缩包可直接按内部文件远程读取。下载许可证和数据权限按源站要求办理。

首次租卡前的清单：

- [ ] 锁定代码提交，记录 `git rev-parse HEAD`、权重 ID/版本/校验值，以及数据/评分版本。
- [ ] 明确采用当前 ReCogDrive 对应的 NAVSIM 1.1 PDMS，不混入 NAVSIM 2.x 缓存和指标。
- [ ] 小数据与权重能获得，远端下载速度与磁盘足够；缺失文件已列清。
- [ ] 准备一个调试 token 和对应日志、相机图像、地图、metric cache 路径，写好单卡 preflight、评分与候选导出命令及输出位置。
- [ ] 写好候选记录字段和通用选轨规则。用合成候选先验证同池选择与全不合格的处理。

通过清单才首次租卡。数据、版本或标签尚不清楚时，先解决它们，不用运行中的 GPU 等待。

## 租卡费用、存储费用与停止条件

### 查到的价格及其适用边界

2026-12-01 读取 [Runpod 官方价格页](https://www.runpod.io/pricing)。Pods 展示价：RTX A5000 24 GB $0.27/小时，3090 24 GB $0.50/小时，A40 48 GB $0.59/小时，4090 24 GB $0.89/小时。这是美元页面参考，不保证地区库存、供给类型或结算仍同价。

首次比较 A40 与可用 24 GB 卡：前者显存余量更大，后者可能更快/更便宜；实际以兼容性和同任务总成本决定。可在 [AutoDL](https://www.autodl.com/) 比较国内资源，本次未拿到可核验的登录后机价，不编“每小时固定几元”的人民币报价。数据/权重源访问速度也要计入选择。

### 第一次必须填的测量表

| 测量项 | 记录什么 |
| --- | --- |
| 推理与采样 | 预热后每场耗时、固定 K 耗时、峰值显存；CUDA 计时前后同步 |
| 特征生成 | 场景数、总耗时、总字节、最长序列，不只测最短场景 |
| 训练 | 真实 batch、单步时间、更新/验证步数、峰值显存 |
| RL | 生成、CPU 评分、backward 分开计时，记录主机内存 |
| 准备 | 下载、解压、依赖编译与权重加载的计费时长 |
| 结束 | 结果可恢复、持久盘正常、GPU 计算费已停止 |

N 场、每场提特征 t_f 秒、batch B、训练 E 轮、每步 t_u 秒时，初估：

$$
T_{\rm GPU}\approx T_{\rm setup}+Nt_f/3600+E\lceil N/B\rceil t_u/3600+T_{\rm evaluation}.
$$

$$
C_{\rm total}=p_gT_{\rm billed}+C_{\rm storage}+C_{\rm transfer}+C_{\rm CPU}.
$$

T 用小时；梯度累积、重复采样、验证按实测修正。GPU 等待 CPU 或下载时，只要仍计费就计入 billed。不要只报训练 kernel 理想耗时。

预算演算，不是实测承诺：假设 A40 仍 $0.59/小时，首次 3 小时 + 第二次 4 小时，算力为 $4.13；可选 RL 再 8 小时，总 15 小时算力 $8.85。实际可能因数据、兼容、收敛更贵，达到会话上限先判断下一段工作和收益，不自动续租。

同一官方页标准网络存储在小于 1 TB 档列出 $0.07/GB/月，100 GB 保留整月约 $7。盘型、地区和停机状态不同收费不同；长期缓存可能比短训练更贵。先用小缓存，结束核对保留费，删除前确认结果已备份。

### 判断缓存和换卡是否真正划算

同一批数据使用 E 轮、每轮重复 VLM 前向耗时 T_f，缓存大致省去 (E−1)T_f，但增加写读、磁盘、传输与维护费。是否划算要比较总费用，不把缓存当免费；官方全量 1–2 TB 不适合本机直接承担。

比较 GPU 看“小时价 × 完成相同任务的耗时”。假设 4090 要 1 小时，A40 要 1.6 小时，则上述价格下分别 $0.89 与 $0.944；A40 小时价便宜但总价更高。这个速度比是演算假设，不是两张卡实测。CPU 评分占主导时先调并行与缓存，不先升级 GPU。

## 阶段 3：第一次短租 GPU，验证原始模型

### 机器怎么选，第一次花多久

选择 Linux x86_64 单张 NVIDIA 卡。24 GB 的 3090/4090 是容量测试候选，不保证当前 batch、图像长度和采样设置必然装得下；48 GB A40/A6000 是更宽裕的候选。建议起始主机内存至少 32 GB，地图/评分进程按内存调整。先看软件兼容、CPU、磁盘、网络和总价，再选卡型。

先给 1 小时调试预算，能推进才延长；第一会话建议上限 3 小时。这是止损预算，不是完成保证。下载和编译能在无 GPU 的同架构准备环境完成时提前做；平台不支持时将这段时间计费，超过预算保存环境和日志，停算力再解决。

开始前确认停机后哪些文件保留、存储怎样收费，优先复用镜像和同地区持久盘。本计划没有实际租赁或启动付费任务。

### 官方启动脚本需要怎样改

不能直接照抄多卡 launcher。先检查单卡配置；Hydra `--cfg job` 可查看解析结果，但导入依赖仍需兼容环境。

| 核查点 | 单卡动作 |
| --- | --- |
| 缓存脚本写死 `--nproc_per_node=8` | 改成 1，不能只设 `GPUS=1` |
| 训练依赖 `MLP_ROLE_INDEX` 等集群变量 | 换成 `torchrun --standalone --nproc-per-node=1`，不依赖未知节点地址 |
| Trainer 默认 devices=8 | 设置 devices=1、num_nodes=1；入口仍需单进程 NCCL 初始化 |
| batch/workers 较大 | 从 batch=1、worker=1 开始；worker=0 时去掉不适用的 prefetch 参数 |
| 当前公开监督训练入口实例化 Agent 后直接训练，规划器权重由 `initialize()` 加载 | 按锁定提交核查调用链。若仍缺调用，在首个训练步前显式加载 Base IL，核对所有预期规划器参数的名称、shape 和数值，固定输入和初始噪声校验输出。新增 z 模块时，只允许预先列出的新参数缺失 |
| `CUDA_LAUNCH_BLOCKING=1` | 排错保留，测吞吐前关闭 |
| 默认上百 epoch | 先限训练/验证步数，不直接跑长任务 |

权重加载与缓存批处理需在锁定提交上复核。[训练入口](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/planning/script/run_training_recogdrive.py) · [Agent](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_agent.py) · [缓存 launcher](https://github.com/xiaomi-research/recogdrive/blob/main/scripts/cache_dataset/run_caching_recogdrive_hidden_state.sh) · [默认训练配置](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/planning/script/config/training/default_training.yaml)。单卡组合待运行验证。

### 第一次会话的执行顺序

1. 检查 GPU/PyTorch/CUDA、文件、剩余磁盘和数据清单，使用锁定版本的依赖，不一次升级所有库。
2. 先用官方 `+preflight=check` 核对单场输入，再跑一次官方 Base IL 评分。单场通过条件是一张前相机与实际评分轨迹叠加图、一行有效 PDMS 分项，以及可重复执行的命令和版本记录。缺输入或评分失败时先定位该 token。
3. 扩到 16–32 个调试场景。保留官方 K=1 参考。另用同一份场景特征，从 8 份独立初始噪声生成 K=8，逐条保存和评分。官方评分入口每场只接收一条轨迹，因此候选导出需另写薄封装，复用规划器采样和同一评分配置。先核对一场确实导出了 8 条及其分数，再批量运行。
4. 导出按场景和候选 ID 关联的轨迹、初始噪声或可复现的种子、采样步数、坐标与单位、PDMS 分项、失败原因和必要图像。按需分别导出训练、开发与留出候选。只完成调试集时，阶段 4 先验证程序，补齐独立数据后再评价。后续 A、C0、C 对照复用按场景保存的初始噪声和采样配置。
5. 主交付产物已导出且预算有余时，提取少量 VLM 缓存，记录每场耗时、字节数和一个真实 batch 的字段、dtype、shape。在同样输入和初始噪声下核对缓存与图像路径的输出。若 SFT 准备已完成，可追加一个监督 backward 并记录规划器梯度与显存。两项可留到 SFT 准备时验证。
6. 在 Mac 检查产物可读、可复算，确认远端需保留的文件可恢复后停 GPU，并核对计算费停止。

必交产物包括单场命令和图、原始预测与完整候选、基线分项表和资源记录。缓存样例及反向传播记录随实际验证保存。失败则记缺失输入、出错命令和报错位置。[官方检查与可视化](https://github.com/xiaomi-research/recogdrive/blob/main/docs/Train_Eval.md#check-inputs-and-visualize-one-navsim-scene)

## 缓存为什么省钱，带回 Mac 后能做什么

冻结 VLM 时，其映射不变，先算 h，再多次训练规划器：

$$
h=F_{\rm VLM}(c),\qquad \pi_\theta(\tau\mid h,z).
$$

z 若只进入缓存之后的规划器，可以复用 h；若改变 VLM 提示、图像或权重，则重新提特征。缓存不等于改变原仓对 CUDA 的要求。

| 文件 | 内容 | 用途与边界 |
| --- | --- | --- |
| 原始数据 | 日志、图像、地图等 | 最终仍需完整图像到轨迹验证 |
| Feature cache | 隐藏特征、历史/状态、训练目标 | 省重复 VLM 前向；不只是几维状态 |
| Metric cache | 评分需要的场景上下文 | 加快评价，不是固定候选的得分 |
| 候选与评分表 | 某个模型采样出的轨迹与分数 | Mac 重排/标注/分析；策略更新后要采新候选 |

区分三类缓存：MiniMind **KV cache** 保存各注意力层的历史 K/V，供同一兼容前缀的后续解码步复用。01 的 **Feature cache** 保存冻结 VLM 的输出特征，供同场景的规划器训练或采样复用。**Metric cache** 保存轨迹评分用的场景上下文。01 首轮评分用 Metric cache，Feature cache 按阶段 3 的预算验证。KV cache 实验安排在 MiniMind，若后续扩展到 VLM 自回归生成或推理部署，再按实际生成入口评估解码缓存。

官方提示完整特征缓存约 1–2 TB，所以只缓存选定场景。未压缩主要张量大小约为：

$$
S_{\rm features}\approx b\sum_{i=1}^{N}L_i d.
$$

其中 b 是每元素字节数、Lᵢ 是该场序列长度、d 是特征维；其他张量、压缩和序列化另计。运行时 padding 还会影响内存，以真实小批次为准。[官方缓存说明](https://github.com/xiaomi-research/recogdrive/blob/main/docs/Train_Eval.md#stage-2-diffusion-planner-imitation-learning)

缓存附带源码、VLM 权重、提示、相机、预处理、历史、dtype 和 token 列表。真实闭环进入新状态后，不能拿原日志的旧图像特征替代新观测。

带回 Mac 后默认做数值分析。35M 纯规划器将来可尝试 CPU/MPS 适配，但当前未验证，需要移除 CUDA 依赖并做数值对照；移植耗时可能大于短租费用，不把它设为必做门槛。

## 阶段 4：关掉 GPU，在 Mac 上核实偏好差异

先做固定生成器的同池对照。两种选择共用候选 ID、K、初始噪声、去噪设置及可行性规则。

| 方法 | 选择规则 | 解释 |
| --- | --- | --- |
| A₁ | 官方 Base IL，K=1 | 复现参考 |
| Aₖ | Base IL 的 K=8 候选，合格候选里按通用分选最高 | 同算力、同池基线 |
| B | Aₖ 同一候选池，合格候选里按通用分加 λ 倍偏好分选最高 | B 对 Aₖ 衡量改变选择规则的效果 |

先列出每个特征在选轨时能否获得。只用当时可见的信息和预测做筛选与打分。若用了真实未来、回放评分或事后 PDMS 来选轨，单列为离线参照，不能声称可在线实现。

在开发集选定 λ、可行性门槛与通用评分方案，冻结已拟合权重和报告指标。两种方法并列时都取最小候选 ID。记录每场是否有合格候选、是否有符合目标风格的合格候选、Aₖ 与 B 是否选了不同轨迹，以及全不合格比例。全不合格的场景保留在总分母，两种方法都记选轨失败。检查停车刷分、重复候选和路线差异。

**先手算分母，再跑统计。** 设预登记场景数为 $N$，至少有一条合格候选的场景数为 $M$，其中至少有一条符合预定风格的场景数为 $H$。对方法 $j$，记最终选中目标风格的场景数为 $S_j$。

$$
\text{可选率}=M/N,\quad \text{目标覆盖率}=H/N,\quad
\text{全场命中率}=S_j/N,\quad \text{有目标时选中率}=S_j/H.
$$

例如 10 场中 8 场可选，5 场含目标，B 选中 4 场。全场命中率为 40%，有目标时选中率为 80%。若 H 为零，最后一项记 NA。Aₖ 和 B 共享 M 与 H。用 $M$ 作换轨率的分母，M 为零时也记 NA。导出缺失、评分异常和整池不合格分开计数，缺失先补跑，未补齐时标明无法完整评价。失败场景不填虚构的碰撞或舒适分，连续指标只在两边均有值的配对场景上比较并列出有效数。

在留出场景上按场景配对汇报，给出样本和日志数、覆盖率、选轨失败率、偏好指标、碰撞与越界、进度和舒适指标。同一个效用打分可用于解释选轨，独立证据来自预先定义的行为变化或留出盲评。有真实反馈时，让目标驾驶员对留出场景做随机顺序的同场景盲评，允许无差异。只有规则标签时，把结论写为驾驶风格控制。报告小样本波动及代表性失败案例。

- [ ] 说明收益来自已有候选选得更好，还是生成覆盖不足需要更新。
- [ ] 特征单位、坐标、道路/周车对齐、缺失值和截断已核对。
- [ ] 给第二次训练提出一个具体目标，例如“早减速轨迹覆盖不足”，而不是“想用 SFT”。

若候选已覆盖目标风格，B 能稳定选中，且满足预设的普通驾驶能力要求，可在首个交付收尾。若候选中有目标轨迹但 B 经常选错，先检查评分与标签。若目标轨迹在候选池中缺失，记录覆盖瓶颈，先找有来源且可评价的监督目标。只有具备可用目标、可核对的 Base IL 初始化，并明确希望提高直接生成的目标风格覆盖率时，才启动条件 SFT。

## 阶段 5 到 6：第二次租卡验证条件 SFT

复用镜像、权重和小缓存。进入租卡前，先在训练集上形成能按场景和条件索引的监督清单，记录场景、z、目标轨迹、来源和可行性结果。优先选同场景中能匹配两种风格的合格轨迹，用于验证条件效应。单条日志轨迹只提供它所对应的监督，筛选候选应标成伪示范。缺失的场景—条件组合先补目标。

开跑时先按阶段 3 的方法确认从 Base IL 初始化，再用 8–16 条样本做过拟合排错。检查 loss、有限梯度、z 编码器参数更新、checkpoint 保存和恢复后的固定噪声输出。区分从 Base IL 初始化与恢复中断训练，后者额外核对优化器、调度器和训练步数。

缓存训练的特殊风险：`use_cache_without_dataset=True` 会跳过通常的 scene filter，`CacheOnlyDataset` 使用 `train_logs/val_logs`。必须核对实际 token 集合，不能命令里写 split 就认为没有泄漏。可用物理分开的缓存或显式日志白名单，验证训练/开发/测试交集为空。

z 先用有解释性的舒适/效率配置，接入规划器条件融合。当前缓存批处理显式挑选字段，随样本加入 z 后还需接通 collate、Agent、规划器训练与采样。新增模块从保持原 Base IL 输出的方式起步，并用固定噪声验证初始输出。训练与推理使用同一 z 定义，未来轨迹只做监督。保留正常回放样本并记录实际比例，C0 和 C 使用相同目标、回放与更新预算。

| 对照 | 实验内容 | 回答什么 |
| --- | --- | --- |
| A₁ / Aₖ | 阶段 4 的官方单轨迹参考 / 同池通用选轨 | 起点能力和同采样预算参考 |
| B | Aₖ 同池的偏好重排 | 改选择规则的收益 |
| C0 | 同数据无 z 的监督微调 | 新数据与额外更新的作用 |
| C | 带 z 的监督微调 | 条件是否有贡献 |
| C+B | C 候选 + 与 B 相同的重排器 | RL 前可用的基线 |

C0/C 从同一 IL 权重开始，报告条件模块参数差异。在固定场景与噪声下交换 z，检查减速时机等预先定义的特征是否按目标方向变化。比较 A、C0、C 的生成能力时，对齐初始噪声、K、去噪步数与选择规则，报告 K=1 及 K 条中目标风格的合格候选覆盖率。比较 B 与 C+B 时固定重排规则。记录伪示范如何产生以及未覆盖哪些场景。

第二会话可先设 2–4 小时预算上限。先跑 100 步测时间再估下一段，不承诺固定小时能收敛。结束保存权重、环境、配置、曲线、开发分项后停 GPU，回 Mac 分析。

在看最终结果前，写清配置控制的目标方向、普通驾驶指标可接受的变化和停止条件。最终报告沿用阶段 4 的失败统计和独立评价，再加入成本和图像到轨迹的耗时。若 SFT 未改善目标风格覆盖或造成不可接受的普通能力退化，保留 B 为当前结果，记录 SFT 失败条件。

## 阶段 7：什么时候值得第三次租卡做 DiffGRPO

同时满足才继续：候选质量仍有具体改善空间；奖励可复算且与目标基本一致；有匹配的 metric cache；知道 C+B 基线；能够解释实际 loss 如何将评分传成梯度。

### 当前源码与标准 GRPO 公式的区别

本次核对发现一个旧文必须纠正的地方：公开 `forward_grpo` 在同场景生成 G 条链，计算组内优势，把截断/归约后的 log-prob 与优势和去噪步权重相乘，并加入参考策略模仿项。**该函数没有标准 PPO 的新旧概率比裁剪目标。** 因此不能拿标准 token GRPO 的公式冒充当前发布实现，也不能因名字叫 DiffGRPO 就宣称机制完全一致。[实际规划器源码](https://github.com/xiaomi-research/recogdrive/blob/main/navsim/agents/recogdrive/recogdrive_diffusion_planner.py)

下面只概括当前代码结构，具体归约逐行检查：

$$
A_i=\frac{R_i-\bar R}{s_R+\epsilon},\qquad
L_{\rm policy}\approx-\operatorname{mean}_{i,k}[A_i d_k\widetilde\ell_{\theta,i,k}],\qquad
L=L_{\rm policy}+\lambda_{\rm BC}L_{\rm reference}.
$$

dₖ 是去噪权重，ℓ̃ 是经过截断/归约的 log-prob，不是最终轨迹未经处理的精确密度。还需对应优势分位数裁剪、参考模仿项和张量轴。标准差当前用 PyTorch 默认样本标准差，手算别混用总体标准差。全同分时相对奖励信号为零，参考项仍可能有梯度。

采样与算 log-prob 的标准差下限、噪声/最终动作裁剪需一起检查，不能把正态密度自动当成所有变换之后的精确密度。确定性 DDIM 推理与 RL 的随机链也要区分。先沿用并说明近似，再单独研究它，不同时改奖励和概率定义。

### RL 的公平对照

D/E 从同一 C checkpoint 开始，共用结构、z、场景、组数、预算和参考模仿系数。若沿用参考模仿项，先确认采样、重算 log-prob 和参考链使用一致的条件，并验证参考 checkpoint 能正确加载。D 用通用奖励，E 只加个体效用。先原样核对 `reward_fn`，再校准个体项量纲，不把拟新增安全门控说成原仓默认。

G=4 可作资源测试，再看是否增到 8。原函数默认 `sample_time=8`，改变前确认 Agent 暴露接口；未暴露就修改调用并保存差异，不编一个不生效的 Hydra 参数。记录奖励方差、全同分组比例和候选多样性。

E 对 D 检验新增奖励的贡献。E+B 对 C+B 检验追加 RL 后的收益。两组比较都固定评测场景、K、初始噪声、去噪配置和选择规则。不同生成器会产生不同轨迹，不能称为同池对照。再给监督基线近似计算预算，区分方法收益与额外计算收益。若 RL 无可靠增益，保留负结果并回到更便宜的方案；无需为了简历强做。

## 完成状态与最小项目成果

截至本次修订，公开源码已做静态核对。以下为待验收产物，模型运行、单卡适配和指标均以实际记录为准。原课程 L0 完成状态保留。

- [ ] 配置、环境和版本记录；一张自己画的数据流图。
- [ ] 本机合成轨迹去噪与偏好评分 demo，能解释量与单位。
- [ ] 首个交付包含 Base IL 单场复现、完整候选与资源记录、A₁/Aₖ/B 对照、失败与覆盖统计、锁定规则后的留出评价，以及标签来源。
- [ ] 给出是否继续 SFT 的依据。若继续，保存权重加载与梯度/恢复记录、C0/C 对照、条件干预和普通能力评价。
- [ ] 包含 GPU、等待、缓存、存储的费用明细。
- [ ] 若做 RL，记录真实 loss 与 D/E/监督对照；不做则写停止依据。

最终能讲清采用什么公开模型、改什么模块、为何这些工作放 Mac、首次 GPU 验证什么、缓存省掉什么、独立收益与局限。没有证据前不填写提升百分比、完整复现或车端部署。

## 扩展什么时候再做

| 扩展 | 触发条件 | 先核实的前提 |
| --- | --- | --- |
| LoRA / VLM 微调 | 冻结表示被证据确认为瓶颈 | 参数范围、数据、预算；旧 VLM 缓存不能继续用 |
| OPD | 教师能可靠指导学生访问的状态 | 观测差异、动作分布与监督接口；固定日志不等于真实学生闭环状态 |
| MOPD | 多教师能力互补已验证 | 教师路由与冲突；单教师项目不强加 |
| DPO | 可靠偏好对 + 可用的动作概率 | 去噪链 log-prob 不自动等于最终轨迹密度 |
| Flow/梯度引导 | 采样时延或覆盖是明确瓶颈 | 新目标、可微代价、同预算对照 |
| DMS/眼动 | 有同步可信、推理可获得的信息 | 长期偏好与短期状态分开 |
| CARLA/Bench2Drive | 本项目完成且问题需要他车响应 | 当前官方 ReCogDrive 闭环训练/评测管线仍未公开，不写成可直接一键复现 |
| ONNX/TensorRT | 已有推理基线和部署需求 | 官方暂无验证过的完整导出/INT8/TensorRT 路径 |
| 另一底座如 DriveTransformer | 要研究联合感知规划且当前主线已完成 | 作为独立项目，不能混记收益 |
| RSI 驾驶实证 | 阶段 4 的同池评价可复现，有多组独立任务 | 按上方 RSI 专题做等预算对照，学习和合成练习可提前完成 |

NAVSIM 非反应式评价里他车通常沿记录运动，不能据此证明反应式并线/博弈能力。明确区别日志候选评价、非反应式仿真和真正反应式闭环。[官方发布范围](https://github.com/xiaomi-research/recogdrive/blob/main/docs/Train_Eval.md#benchmark-and-deployment-notes)

## 原理学习资源与掌握标准

每个主题按“能解释机制 → 公式对应张量 → 小 demo → 一个失败反例”验收。学习在 Mac 完成，不在租卡时追视频。

| 顺序与主题 | 资料网站 | 学到什么程度 |
| --- | --- | --- |
| 张量、梯度、冻结 | [PyTorch 基础](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) | 小网络 forward/backward，区分参数、激活、梯度 |
| SFT、RM、拒绝采样 | [Lambert L1/L2](https://rlhfbook.com/course) | 对同候选写出重排、筛选 SFT、RL 三条流程，分清策略和评分器 |
| 扩散生成 | [DDPM](https://arxiv.org/abs/2006.11239)、[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) | 本机去噪 demo，区分生成时间与驾驶时间、训练目标与采样 |
| 注意力与条件 | [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)、ReCogDrive DiT 源码 | 小张量算 Q/K/V、softmax，指出场景/动作/z 的通路 |
| 偏好数据与 BT | [奖励模型章](https://rlhfbook.com/c/05-reward-models)、[L8](https://rlhfbook.com/course) | 手算概率并拟合简单效用，区分真实人评与合成配置 |
| 策略梯度/GRPO | [L3/L4/L5](https://rlhfbook.com/course)、[DeepSeekMath](https://arxiv.org/abs/2402.03300) | 手算组优势，解释标准 GRPO 和当前 DiffGRPO loss 差异 |
| 遗忘与投机 | [L9/L10](https://rlhfbook.com/course) | 停车/绕圈反例，设计正常回放和独立评价 |

第一次 GPU 前会讲去噪和冻结，第二次前会讲条件与标签，RL 前会讲实际 log-prob、优势和模仿项。不要求先学完所有模型史或分布式课程；原有课程学习标记在下方保留。

## Nathan Lambert 课程索引与原有学习状态

### 免费学习入口

- [课程官网](https://rlhfbook.com/course)，包含视频、每讲 PDF、讲义和勘误。
- [YouTube 完整播放列表](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)，按课程顺序观看。
- [免费在线书](https://rlhfbook.com/)，查公式、推导和参考论文。
- [配套代码](https://github.com/natolambert/rlhf-book/tree/main/code)，对应 SFT、奖励模型、策略梯度、DPO 和蒸馏练习。

### 按课程体系学习，并对应自己的项目

课程按当前项目缺口选读，执行顺序以前面的阶段表为准。L6 DPO、L7 蒸馏与 Agents 为选学，不阻塞主线。原有完成标记保留，下面是课程索引，不是另一套必做项目。

| 完成 | 课程与视频直达                                                             | 个人学习目标及项目对应                                                                           |
| ---- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [x] | [L0 后训练数学基础](https://www.youtube.com/watch?v=MMDNaeIFVy8)            | 对照 03 的公式，手算 token CE、PPL、正反向 KL、序列 log-prob 和 mask。已有 RL 基础可按薄弱处复习 |
| [ ]  | [L1 后训练全景](https://www.youtube.com/watch?v=o6l6tJQgUg4)                | 画出 ReCogDrive 三阶段训练，标出输入、监督、更新参数和评测，区分阶段目标                         |
| [ ]  | [L2 IFT、奖励模型与拒绝采样](https://www.youtube.com/watch?v=4gIwiSPmQkU)   | 区分 SFT、规则 reward、学习型 RM 和 best-of-N；对应原博士 IRL 奖励与新项目偏好标签               |
| [ ]  | [L3 策略梯度数学](https://www.youtube.com/watch?v=K_Sj_-1BUMM)              | 从熟悉的 PPO 推到 token 策略，再核对扩散随机转移，解释优势、baseline 与采样概率                  |
| [ ]  | [L4 RL 实现与实践](https://www.youtube.com/watch?v=i-AIMpZHgeg)             | 追踪 loss 归约、batch/sequence/token 维度、策略版本与训练推理差异，对照 DiffGRPO 实现            |
| [ ]  | L1–4 对应 Q&A，见课程总页                                                 | 核对概率比 shape、优势估计、token/sequence 奖励。写出自己实现中各变量的维度                      |
| [ ]  | [L5 推理模型与 RLVR](https://www.youtube.com/watch?v=o4AB5xHIDdM)           | 判断驾驶中的规则打分何时可验证，说明仿真误差和代理目标的局限                                     |
| [ ]  | [L6 DPO](https://www.youtube.com/watch?v=6g6b4gvO-y0)                       | 手算 chosen/rejected 相对概率，区分人类偏好、规则偏好与用户条件，检查连续动作的概率接口          |
| [ ]  | [L7 合成数据与现代后训练](https://www.youtube.com/watch?v=6nyJ8y8ghsE)      | 选学 OPD，区分学生 rollout、教师分布与固定教师示范；有多教师需求时再读 MOPD                      |
| [ ]  | [L5–7 Q&amp;A 与勘误](https://www.youtube.com/watch?v=gB-bYUECpzE)         | 特别检查 L7 的 KD-as-RL-advantage 修正、KL 与 Bradley–Terry 推导勘误，按更新版本整理公式        |
| [ ]  | [L8 偏好与偏好数据](https://www.youtube.com/watch?v=Y2tv5vuaxFs)            | 衔接博士驾驶员主观比较，说明配对条件、用户差异、标签可靠性和留出驾驶员评测                       |
| [ ]  | [L9 过度优化与 reward hacking](https://www.youtube.com/watch?v=y04JhXpiI4s) | 构造 PPO 停滞/绕圈和 Link Matching 迎合伪标签的反例，对照 03 的面试回答                          |
| [ ]  | [L10 正则化、泛化与遗忘](https://www.youtube.com/watch?v=IwpYxANrpUs)       | 对照 HIG-TD3、MAS 与 BC 回放，设计相同更新预算的能力保持实验，检查结论适用条件                   |
| [ ]  | [L11 工具调用与 Agents](https://www.youtube.com/watch?v=GMry2DzC304)        | 补 agent RL 基础，区分 token、工具调用、车辆动作与环境反馈的时间尺度                             |
| [ ]  | L8–11 对应 Q&A，见课程总页                                                | 复习领域能力整合、KL 与训练配方，记录对本项目可适用的假设                                        |
| [ ]  | [L12 评测](https://www.youtube.com/watch?v=dFafQmClYq4)                     | 写训练 reward 与独立评测的对应表，按驾驶员/路线切分，避免把同源打分当独立效果                    |
| [ ]  | [L13 Character Training](https://www.youtube.com/watch?v=xECWRYBxq1E)       | 扩展阅读，思考行为规范与风格条件的关系，驾驶偏好需要独立验证                                     |

每次一讲或半讲加一个与当前阶段相关的小练习。先有数据和评测协议，再完成监督基线，随后进入 RL；蒸馏另设选学练习。课程学完时间由理解与实践决定，不以播放完成代表掌握，也不把讲次顺序直接当成项目实验顺序。

## 第 2 课加练 Karpathy 的神经网络训练六步法

**位置与时间**　读完第 2 课的形状与 RoPE 就能开始，MoE 可选。建议 6 小时，分三次，每次两阶段。前两阶段看数据和损失，中间两阶段查记忆和泛化，最后两阶段选配置和测集成。本节在首轮 44 小时之外单独计时。已完成的官方 CPU 推理保留，四回答和 GRPO 仍待你亲手做。

主读 [Andrej Karpathy · A Recipe for Training Neural Networks，2019-04-25](https://karpathy.github.io/2019/04/25/recipe/)。每次只读与实验同号的小节。原文中有图像分类案例，下面把观察图片换成查看 token，把检查未来信息泄漏、只监督回答和 EOS 加到训练前。具体任务、阈值和超参数是教学设计。

**本节只解决一个问题**　输入两个符号 a、b，模型能否学会在分隔符后复述 a？例如看到 `[1,6,11,3]` 要预测 6，再预测结束符 2。若连这个任务都学不会，可以先排查代码，暂时不用猜大模型知识够不够。

| 代码入口 | 先找什么 | 本节如何简化 |
|---|---|---|
| [SFTDataset](dataset/lm_dataset.py) | generate_labels 怎样把非目标置为 -100 | 手造 ID 与 mask，排除聊天模板的随机处理 |
| [MiniMindForCausalLM.forward](model/model_minimind.py) | x、y 在哪一行移位，ignore_index 忽略什么 | 直接调用本地类，词表 12、隐藏维 32、1 层、4 个 Q 头、2 个 KV 头 |
| [train_epoch](trainer/train_full_sft.py) | backward → unscale → 裁剪 → step → 清梯度 | CPU FP32，固定学习率，整批更新，不做混合精度、梯度累积和分布式训练 |

### 准备一次实验目录

沿用已经跑通的终端。下方每段在同一 zsh 窗口执行。实验只写仓库外的新目录，不读取官方权重。人工 ID 没有中文词义，不要用官方 tokenizer 解码。

```zsh
setopt interactivecomments                                   # 让 zsh 把行尾 # 识别为注释
cd "/Users/jiaxin/JiaxinCode/FindJob/找工作/秋招管理/minimind"  # 进入本地源码根目录
export MM_REPO="$PWD"                                        # 让仓库外脚本能导入本地 model
export MM_LAB="$HOME/minimind-rl-lab"                        # 与第 1 课共用实验根目录
mkdir -p "$MM_LAB"                                           # 缺少目录时创建
recipe_dir=$(mktemp -d "$MM_LAB/recipe.XXXXXX")              # 每轮用新目录，避免覆盖旧记录
echo "$recipe_dir"                                           # 记下路径，下一次继续用
git rev-parse HEAD > "$recipe_dir/commit.txt"                # 记录本地源码提交号
python -c 'import sys,torch,transformers; print(sys.executable,torch.__version__,transformers.__version__)' | tee "$recipe_dir/env.txt" # 核对解释器
git grep -nE 'generate_labels|labels = ' -- dataset/lm_dataset.py # 找真实标签的构造
git grep -nE 'ignore_index|x, y =|attn_dropout' -- model/model_minimind.py # 查移位与正则
git grep -nE 'backward|unscale_|clip_grad_norm_|scaler.step|zero_grad' -- trainer/train_full_sft.py # 核对训练顺序
```

若找不到 Python，先回到第 1 课的环境。此次核验使用 `conda activate minimind-rl` 对应的解释器。跨天继续时恢复第 1 课变量，执行 `ls -dt "$MM_LAB"/recipe.*` 查目录，再用 `recipe_dir="$MM_LAB/recipe.实际后缀"` 指向原目录。已有脚本就从对应阶段继续。

### 保存一次脚本，分六次执行

复制整块到单独成行的 PY 为止。第一次只读 pairs、batch 和 data 分支。第二遍看 make、probs、score，第三遍再读 fit。后面每个命令只运行指定分支。模型对象不跨进程保留，阶段 5 只把选中的超参数交给阶段 6。

```zsh
cat > "$recipe_dir/recipe.py" <<'PY'                         # 原样写入 Python，目录由上一步创建
import math, random, sys, time
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.set_num_threads(1)                    # 小矩阵用一个 CPU 线程，便于比较
stage = sys.argv[1]                         # 读取命令行中的 data / check 等
pairs = [(a, b) for a in range(4, 12) for b in range(4, 12)]
random.Random(42).shuffle(pairs)            # 数据划分固定，不随模型种子改变
train, dev, test = pairs[:40], pairs[40:52], pairs[52:]

def batch(rows):
    x = torch.tensor([[1, a, b, 3, a, 2, 0] for a, b in rows])
    y = torch.full_like(x, -100)            # prompt 和 padding 不计入损失
    y[:, 4:6] = x[:, 4:6]                  # 仅监督答案和 EOS，不手动左移
    return x, y

def make(seed, drop):
    torch.manual_seed(seed)                 # 每次重新初始化，避免继承上次训练
    cfg = MiniMindConfig(hidden_size=32, num_hidden_layers=1, vocab_size=12,
                         num_attention_heads=4, num_key_value_heads=2,
                         intermediate_size=64, max_position_embeddings=16,
                         dropout=drop, flash_attn=False)
    return MiniMindForCausalLM(cfg)          # 随机小模型，用本地类，不加载 pth

@torch.no_grad()
def probs(net, rows):
    net.eval()                              # 验证时关掉 dropout
    x, _ = batch(rows)
    return net(x[:, :4]).logits[:, -1].softmax(-1)  # 只给前缀，预测第一个答案

def score(p, rows):
    gold = torch.tensor([a for a, b in rows])
    nll = -p[torch.arange(len(rows)), gold].clamp_min(1e-12).log().mean()
    acc = (p.argmax(-1) == gold).float().mean()
    return round(nll.item(), 6), round(acc.item(), 4)  # 越小越好、越大越好

def fit(rows, lr, drop, seed=7, steps=60, trace=False):
    net = make(seed, drop)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.)
    x, y = batch(rows)                      # 每步使用同一完整训练批
    for step in range(1, steps+1):
        net.train()                         # 上次验证调用了 eval，必须切回来
        opt.zero_grad(set_to_none=True)
        loss = net(x, labels=y).loss        # 本地 Dense 的移位交叉熵
        assert torch.isfinite(loss), step
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if trace and step in (1, 10, 30, steps):
            print("step", step, "更新前CE/梯度范数", round(loss.item(),4), round(norm.item(),4),
                  "更新后训练", score(probs(net, rows), rows), "验证", score(probs(net, dev), dev))
    return net

if stage == "data":
    assert len(set(train + dev + test)) == 64
    assert not set(train) & set(dev) and not set(test) & set(train + dev)
    x, y = batch(train)
    print("划分", len(train), len(dev), len(test), "答案频数", torch.bincount(x[:,1], minlength=12)[4:])
    print("输入", x[:3], "标签", y[:3], "预测位置", (y[0,1:] != -100).nonzero().flatten())
    assert (x[:,1] == y[:,4]).all() and (y != -100).sum() == 80
elif stage == "check":
    net = make(7, 0.).eval()
    x, y = batch(train)
    with torch.no_grad():
        out = net(x, labels=y)
        lp = out.logits.log_softmax(-1)
        manual = -(lp[torch.arange(len(x)),3,x[:,1]] + lp[:,4,2]).mean()/2
        torch.testing.assert_close(manual, out.loss)
        changed = x.clone()
        changed[:,4] = 0                    # 故意改未来答案，前面预测必须不变
        torch.testing.assert_close(out.logits[:,:4], net(changed).logits[:,:4])
    print("均匀CE/初始CE/手算CE", math.log(12), out.loss.item(), manual.item())
    common = x[:,1].bincount().argmax()     # 只在训练集找最常见答案
    print("常数验证准确率", sum(a == common.item() for a,b in dev)/len(dev))
    print("随机模型验证", score(probs(net, dev), dev))
elif stage == "overfit":
    net = fit(train[:4], .01, 0., steps=100, trace=True)
    print("四条预测", probs(net, train[:4]).argmax(-1).tolist(), "目标", [a for a,b in train[:4]])
elif stage == "regularize":
    for drop in (0., .15):
        print("dropout", drop)
        fit(train, .003, drop, trace=True)
elif stage == "tune":
    rng = random.Random(42)                 # 独立于 torch 的搜索种子
    trials = [(.003, 0.), (.003, .15)] + [(10**rng.uniform(-3,-2), rng.choice([0.,.15])) for _ in range(4)]
    results = []
    for lr, drop in trials:
        net = fit(train, lr, drop)
        nll, acc = score(probs(net, dev), dev)
        print("lr/drop/dev_nll/dev_acc", lr, drop, nll, acc)
        results.append((nll, -acc, lr, drop))
    _, _, lr, drop = min(results)           # 先最小验证 NLL，再最大准确率
    print("选定", lr, drop)
    import json
    from pathlib import Path
    Path(__file__).with_name("choice.json").write_text(json.dumps([lr, drop]))
elif stage == "final":
    import json
    from pathlib import Path
    lr, drop = json.loads(Path(__file__).with_name("choice.json").read_text())
    start = time.perf_counter()
    models = [fit(train, lr, drop, seed=s) for s in (7, 17, 27)]
    p = torch.stack([probs(net, test) for net in models])  # [3,12,12]
    print("固定单模型", score(p[0], test), "等权集成", score(p.mean(0), test))
    print("三次训练和评估总秒数", round(time.perf_counter()-start, 3))
else:
    raise SystemExit("请用 data/check/overfit/regularize/tune/final")
PY
python -m py_compile "$recipe_dir/recipe.py"                 # 无输出表示语法检查通过
```

以下参考值来自本地临时目录的一次 CPU 运行（PyTorch 2.15.0、Transformers 4.57.6）。你自己的结果另记，版本和数值实现可能造成差异。每条命令的 PYTHONPATH 只在本次调用中加入仓库路径，tee 把标准输出同时送往屏幕和文件。

### 阶段 1　Become one with the data　先证明你读懂了样本

```zsh
PYTHONPATH="$MM_REPO" python "$recipe_dir/recipe.py" data | tee "$recipe_dir/01-data.log" # 只查数据，不建模型
head -n 8 "$recipe_dir/01-data.log"                         # 对照前三行的输入、监督标签和频数
```

先在纸上标注第一条。0 是填充，1 是开头，2 是 EOS，3 是分隔符，4–11 是内容。8×8 共 64 种有序组合，按组合拆为 40/12/12。不同集合能共享单个符号，不能共享整对。它测的是未见组合上的复制能力。

| 从 0 起的位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 输入 | 1 | 6 | 11 | 3 | 6 | 2 | 0 |
| labels | -100 | -100 | -100 | -100 | 6 | 2 | -100 |
| 这行 logits 的目标 | 忽略 | 忽略 | 忽略 | 6 | 2 | 忽略 | 无 |

**验收**　预测行应为 3 和 4，训练批有效目标共 80 个。若第一目标落在第 4 行，网络已看见答案。打开源码看 `labels[..., 1:]`，外部不要再移一次。迁移到驾驶数据时把组合 ID 换成场景或日志 ID，查相邻帧泄漏。

### 阶段 2　Set up the training and evaluation skeleton　基线和自检

```zsh
PYTHONPATH="$MM_REPO" python "$recipe_dir/recipe.py" check | tee "$recipe_dir/02-check.log" # 不更新权重，检查 CE 与因果性
```

设第 i 条数据在第 t 行预测符号 k 的概率是 $p_{i,t}(k)$，批大小为 B。脚本用两种算法核对同一损失。

$$
L_{train}=-\frac1{2B}\sum_i[\log p_{i,3}(a_i)+\log p_{i,4}(2)],\qquad
NLL_{answer}=-\frac1B\sum_i\log p_{i,3}(a_i).
$$

1. **数量级。** 均匀分布的 CE 为 $\ln 12\approx2.485$。随机模型初始化实测约 2.528。随机权重的 logits 未必相等。若换成预训练权重，不再用这个数作初始化标准。
2. **手工复算。** manual 先按位置与 ID 取 log-prob，再平均。若与 out.loss 不一致，逐个检查移位、有效目标数和 EOS。验证 NLL 只看答案，避免模型只学会 EOS 就显得进步很大。
3. **因果性。** 换掉第 4 位答案，0–3 行 logits 应不变。若断言失败，先查 eval、注意力掩码与索引，再考虑优化器。
4. **简单基线。** 用训练集中最常出现的答案恒定作答。本次常数和随机模型在 12 条验证样本上都为 0%，这是一次小样本观察。均匀随机抽一个词表 ID 的期望命中率是 1/12。

### 阶段 3　Overfit　故意记住四条

```zsh
PYTHONPATH="$MM_REPO" python "$recipe_dir/recipe.py" overfit | tee "$recipe_dir/03-overfit.log" # 同四条反复学，学习率 0.01，无 dropout
tail -n 2 "$recipe_dir/03-overfit.log"                      # 对照最终预测和目标，检查是否逐条一致
```

看 fit 的顺序。清旧梯度 → 前向 → 反传 → 限制梯度范数 → 更新。裁剪把整组梯度近似缩放为 $g'=g\min(1,1/\|g\|_2)$，打印值是裁剪前范数。每行 CE 在更新前计算，训练和验证二元组是更新后的（答案 NLL，准确率）。

参考运行第 10 步训练 4/4，验证 1/12。第 100 步训练 CE 约 0.0003，验证 NLL 升到约 8.88。解释一下，为什么网络对没见过的组合可能越来越自信地答错？

**卡住时按顺序排查**　四条目标是否正确 → 梯度是否有限且非零 → optimizer 是否拿到了正在前向的参数 → 是否调用 step → 尝试更小的学习率。不要先增加层数。这里的四条是四个有标签的示范，第 3 课的四条是同一题采样的四个回答。

### 阶段 4　Regularize　让验证集决定正则是否有帮助

```zsh
PYTHONPATH="$MM_REPO" python "$recipe_dir/recipe.py" regularize | tee "$recipe_dir/04-reg.log" # 两组均重新初始化，用全部 40 条训练样本
grep -E '^dropout|^step 60 ' "$recipe_dir/04-reg.log"        # 只对比相同训练步数的两组
```

两组都固定种子 7、60 步、学习率 0.003、权重衰减 0。只改 dropout。训练时 $m\sim\mathrm{Bernoulli}(1-p)$，输出 $h'=mh/(1-p)$，因而期望保持不变。验证时切到 eval，不再随机丢弃。no_grad 只控制梯度记录，不能替代 eval。

本次 p=0 的验证 NLL 为 0.464，准确率 10/12。p=0.15 时约 0.950、7/12。先在日志上标出训练与验证 NLL 的差距，再判断更强正则是否值得。阶段 3 与 4 同时改变样本量和学习率，不能用它们直接推断 dropout 的效果。若想研究早停，先约定用验证 NLL 最低的检查点，保留当时权重，别拿最后一步冒充最佳步。

### 阶段 5　Tune　复现截图里的调参思路

```zsh
PYTHONPATH="$MM_REPO" python "$recipe_dir/recipe.py" tune | tee "$recipe_dir/05-tune.log" # 两组基线加四组随机配置，每组从相同初始化开始
grep '^lr/drop' "$recipe_dir/05-tune.log" | sort -k4,4n     # 第四列为验证 NLL，按数值从小到大排列
cat "$recipe_dir/choice.json"                               # 依次是选中的学习率和 dropout
```

学习率按 $u\sim U(-3,-2),\eta=10^u$ 抽样，相同比例区间得到相似机会。如果 6 次预算做 2×3 网格，学习率只有两个取值。随机抽取可以覆盖更多不同学习率，但某个 dropout 也可能一次都没抽中。所以先显式保留两组基线。参考运行的四次随机抽样恰好全抽到 p=0。

本次选中学习率约 0.00475、p=0，验证 NLL 约 0.084。多组准确率都是 100%，预测正确答案时的置信度仍不同。先按预定 NLL 排序，再以准确率打破平局。所有候选只用开发数据，选完就冻结。若要换搜索范围，安排在下一阶段之前。

### 阶段 6　Squeeze out the juice　比较单模型与集成

```zsh
test -s "$recipe_dir/choice.json" && echo "已找到选定配置"    # 若没有输出，检查路径或先完成阶段 5
PYTHONPATH="$MM_REPO" python "$recipe_dir/recipe.py" final | tee "$recipe_dir/06-test.log" # 三个种子重训，冻结方案后统一打开测试集
ls -lh "$recipe_dir"                                       # 核对版本、环境、脚本、配置和六份日志
```

固定种子 7 的模型作单模型基准。集成用种子 7、17、27 的**概率**平均 $\bar p(k|x)=\frac13\sum_j p_j(k|x)$，再取概率最大的 ID。脚本里形状为 [模型数，样本数，词表大小]，mean(0) 消去模型维。平均 logits 再 softmax 通常给出另一种分布。

实测单模型和集成都答对 12/12，NLL 分别约 0.0477 和 0.0334。能说本次正确答案的平均负对数似然降低，不能宣称准确率提高。集成要跑三次前向，日志时间包含重训，不是部署延迟。小测试集每错一题就差 8.33 个百分点，保留失败记录，别看完测试再选种子。部署预算有限时到第 6 课思考如何把集成知识蒸馏给单模型。

### 回到真实 MiniMind 和强化学习

- [ ] 保存六份日志，闭卷解释「第 3 行为什么预测第 4 位」「训练全对为什么还要验证」「集成的收益是否值得成本」。
- [ ] 回到[原生权重准备](#准备第-3-课的原生权重)，按[保存实验脚本](#保存实验脚本)运行 inspect 和 sft。对照人工任务的固定位置 3 与真实 prompt 的 P−1，检查模板、有效目标数和 EOS。不要把玩具学习率搬到 64M 权重上。
- [ ] 进入第 3–4 课后，先手工检查四回答 verifier，再检查全同分、概率比和 KL。第 9 课回看阶段 5，指出哪些搜索规则由人固定、哪些信息能改变下一轮实验。

**另两篇按需读。** [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) 选读字符生成和不同训练阶段的输出，练习观察样本变化。回 MiniMind 固定 prompt 和解码设置比较输出，注意 RNN 的递推状态与 Transformer 的前缀注意力不同。[Deep Reinforcement Learning: Pong from Pixels](https://karpathy.github.io/2016/05/31/rl/) 留到第 4 课，读策略梯度和回报加权。把游戏观察、动作、回报映射到前缀、token、组内优势，再指出 GRPO 额外用了旧策略概率比与裁剪。

[回到学习路线](#从哪里接着学)
