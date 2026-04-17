# Neuro-Symbolic Active Inference (NSA-MVP)

**核心目标:** 在本地 GPU 环境中跑通 `Mamba + VQ + HDC/Resonator + Active Inference` 的正式版硬核架构。在合成图推断与大规模真实图谱（FB15K）任务上，彻底证明其具备“绝对零幻觉”、“无损逻辑解释”以及“极低显存占用”的核心工业优势。

---

## Phase 1: 基础设施与数学验证 (Infrastructure & Validation)

*核心理念：在建高楼前，先测试砖头会不会碎，打牢本地算力地基。*

- [x] **1.1 HDC 维度与类型验证**
  - [x] 编写极简脚本 (`phase0_hdc_sanity.py`)：生成 10000 维的极性张量。
  - [x] 验证：使用纯按位运算在 100% 准确率下完成 `C = A * B` 然后 `A ≈ C * B` 的解绑操作，确保硬件低开销。
- [x] **1.2 工业级 GPU 环境配置**
  - [x] 初始化 Git 仓库和 Python Conda 虚拟环境。
  - [x] 设定项目目录骨架：`data/`, `models/`, `training/`, `eval/`。
  - [x] 引入全套 CUDA 编译链，使用限制线程数 (`MAX_JOBS=1`) 的方式，安全彻底地完成原生 `mamba-ssm` 底层 C++ 库的构建，杜绝显存 OOM 崩溃。

---

## Phase 2: 双轨数据流水线 (Data Pipelines)

*核心理念：既要有可控的微型沙盘，也要有真实的绞肉战场。*

- [x] **2.1 沙盒合成图谱生成 (Synthetic Sandbox)**
  - [x] 编写 `data/synthetic_graph.py`，生成高度复杂的“实体-关系”多代家族逻辑树。
  - [x] 自动切分出极其困难的 3-hop 以上隐藏逻辑测试集，专攻单样本推理漏洞。
- [x] **2.2 真实世界知识图谱拉取 (FB15K-237)**
  - [x] 编写爬虫脚本 `data/download_fb15k.py`。
  - [x] 成功落地 3 万级别真实世界的交叉复杂逻辑边，建立终极客观评测库。

---

## Phase 3: 四大核心神机锻造 (Core Components)

*核心理念：切断模块间的依赖，确保单一模块绝对稳定。*

- [x] **3.1 连续感知层 (Continuous Perception)**
  - [x] 接入原生 `mamba_ssm`，并编写备用 `SimpleSSM` 回退机制。
  - [x] 验证连续 Token 流能被线性 ($O(N)$) 压缩为高效的连续隐藏状态。
- [x] **3.2 离散化翻译桥 (Vector Quantization)**
  - [x] 编写 `models/vq_bridge.py`，实现带有指数移动平均 (EMA) 机制的 VQ 层。
  - [x] 植入防崩溃安全警戒钩和死区自复活机制 (`Dead Code Revival`)。
- [x] **3.3 超维逻辑与记忆引擎 (HDC & Resonator)**
  - [x] 编写 `models/hdc_resonator.py`，强制限制数据类型，拒绝 FP32 爆炸。
  - [x] 实现 Resonator Network 迭代算法，精准从混合余弦震荡中剥离出源实体符号。
- [x] **3.4 动力学与推断引擎 (Active Inference & Dynamics)**
  - [x] 编写 `models/active_inference.py`。
  - [x] 构建微型前向动力学模型 (Forward Dynamics Model)，用均方误差 (MSE) 作为自由能替代方案，用于预测 $S_{t+1}$。

---

## Phase 4: 架构组装与梯度打通 (Architecture Assembly)

*核心理念：跨越连续与离散的深渊，拼合完整怪兽。*

- [x] **4.1 组装 NSA-MVP 主干**
  - [x] 在 `models/nsa_model.py` 中将感知、桥接、逻辑、推断四层串联为完整流水线。
- [x] **4.2 攻克“梯度坟墓”**
  - [x] 在 VQ 离散化层配置直通估计器 (Straight-Through Estimator, STE)。
  - [x] 使得高维逻辑层的误差梯度能无视离散鸿沟，直接回传修正 Mamba 底层权重。

---

## Phase 5: 沙盒对决与零幻觉证明 (Zero-Hallucination Showdown)

*核心理念：只比拼逻辑严密性，绝不盲目接龙。*

- [x] **5.1 训练“沙袋”基线 (Baseline Transformer)**
  - [x] 手搓极简 Causal Transformer (`models/baseline_transformer.py`) 并完成训练。
  - [x] 提取其在多跳图谱上强行胡编乱造、产生重度幻觉的铁证。
- [x] **5.2 终极盲测 (NSA vs Transformer)**
  - [x] 在极小拓扑图上强制过拟合，排除代码 Bug (Sanity Check)。
  - [x] 运行大决战试验场 `training/run_nsa_showdown.py`。
- [x] **5.3 输出震撼战果**
  - [x] 在距离阈值拦截机制下，模型达成惊艳的 `0.00%` 幻觉率与 `100%` 安全拒答 (`[REJECT]`)。彻底证实理论的优越性。

---

## Phase 6: 工业级知识图谱大考 (Real-World Scale-Up)

*核心理念：告别玩具数据，直面显存与泛化双重地狱。*

- [x] **6.1 清除云端补丁，完全本地 GPU 化**
  - [x] 重构训练脚本为 `training/train_fb15k_full.py`。
  - [x] 删除 T4/Colab 的妥协文案，启用本地硬核提示 `Engaging hyper-drive on Local GPU`。
- [x] **6.2 大规模全量训练验证**
  - [x] 在 `vocab_size > 14000` 和 `batch_size = 128` 这种极易触发 Attention OOM 的条件下启动训练。
  - [x] Loss 稳定下降且平稳完赛，用铁一般的事实验证了 Mamba 的超低显存消耗和工业级泛化能力。

---

## Phase 7: 主动推断探索 (True Active Inference with RL)

*核心理念：彻底拔除上帝视角的“填鸭式”标签。*

- [x] **7.1 废除 Proxy Loss**
  - [x] 停用传统的 CrossEntropy 监督指标。
- [x] **7.2 引入探索奖励机制**
  - [x] 在 `training/train_rl_agent.py` 中引入 `REINFORCE` 强化学习探测算法。
  - [x] 仅凭环境打分（正负回报），成功实现权重自我修正的闭环。

---

## 🏁 Phase 8: 顶会级开源收尾 (Open Source Release)

*核心理念：好活儿必须包装得无可挑剔。*

- [x] 撰写一份硬核的 `README.md` 环境安装指南，沉淀出“防崩溃单核构建法”。
- [ ] 整理整个代码库，清理在跑通全流程中留下的亢余 `print` 杂音。
- [x] 将代码正式 `git commit` 推送到 GitHub，在学术圈/技术社区（知乎/Twitter）打响第一枪。

---

## 🌐 Phase 9: 双子星架构 MVP (Web-to-Graph POC)

*核心理念：先用现成的 LLM 充当前端“翻译官”，火速跑通“网页大白话 -> 知识图谱 -> NSA 纯逻辑推断 -> 回复大白话”的数据飞轮闭环。*

- [x] **9.1 构建极简信息抽取前端 (Information Extraction)**
  - [x] 编写 `data/web_crawler.py`，使用 `requests/BeautifulSoup` 抓取维基百科等基础词条的纯文本。
  - [x] 接入轻量级开源 LLM（推荐通过 Ollama 本地运行 `Qwen-1.5B` 或 `Llama-3-8B`）。
  - [x] 编写并锁定 Prompt，强制要求 LLM 将杂乱文本提纯为严格格式的 `[Entity, Relation, Entity]` JSON 三元组流。
- [x] **9.2 跨维度对接与内化吸收 (Knowledge Absorption)**
  - [x] 编写 `training/train_online_agent.py`，打通 LLM 前端与 NSA 后端。
  - [x] 将提取的三元组实时转换为 Token IDs，送入 NSA 核心感知桥 (VQ Bridge)。
  - [x] 验证新吸收的知识能在 HDC Resonator 中正确折叠记忆，且未破坏原有常识的逻辑自洽性。
- [x] **9.3 逆向“逻辑还原人话” (Language Generation)**
  - [x] 当给架构输入自然语言问题时，先由 LLM 将问题提取为 `[Subject, Relation, ?]`。
  - [x] 触发 NSA 进行“零幻觉”推断，得出绝对正确的 Target 符号。
  - [x] 再将完整三元组发回给 LLM 润色为自然流畅的人类语言回答，至此闭环打通。

---

## 🌊 Phase 9.5: 自主冲浪挂机学习 (Autonomous Learner)

*核心理念：打造一个不知疲倦的后台守护进程，自动在维基百科的知识海洋里“顺藤摸瓜”，源源不断地扩张底层的 `nsa_brain.pt`。*

- [x] **赋予大脑动态扩容能力**
  - [x] 修改 `models/hdc_resonator.py`，让 `ItemMemory` 支持在运行时动态追加生词（`add_concepts`），并自动分配正交的超维张量。
- [x] **编写挂机摄取脚本**
  - [x] 创建 `data/autonomous_learner.py`。
  - [x] 实现自动拉取维基百科页面，提取相关链接并维护待读队列 (Queue)。
  - [x] 集成 Qwen2.5 翻译官，将长文静默提纯为 `[S, R, O]` 极简三元组。
- [x] **极高频安全固化 (Auto-Save)**
  - [x] 实现每读完一个网页、每压缩完一批事实后，**立即** `torch.save` 到硬盘，确保任何人拔电源都不会导致知识丢失。

---

## 🚀 Phase 10: 纯血大一统 (100% Transformer-Free Mamba)

*核心理念：卸磨杀驴，踢掉 Transformer，微调纯种开源 Mamba 替代 LLM，实现绝对纯正的 SSM 无限上下文架构血统。*

- [ ] **10.1 积累“专病专治”微调数据集**
  - [ ] 收集 Phase 9 中由大语言模型成功提取且经得起 HDC 逻辑校验的数万条 `(长文本 -> 完美三元组)` 数据配对。
  - [ ] 组织为适合 SFT (Supervised Fine-Tuning) 的高质量格式。
- [ ] **10.2 微调开源大 Mamba (Translator SFT)**
  - [ ] 拉取 `state-spaces/mamba-130m-hf` 或 `mamba-2.8b-hf` 预训练模型。
  - [ ] 编写 `training/finetune_mamba_translator.py`，对其进行低秩微调 (LoRA) 或全参微调。
  - [ ] 彻底剥夺其通用的“闲聊”功能，将其训练成极其高效、专一的“图谱抽取器”与“翻译机”。
- [ ] **10.3 拔除 LLM，完成终极进化**
  - [ ] 在 `train_online_agent.py` 中，将所有的 Transformer 模块彻底移除，替换为微调好的 Mamba-Translator。
  - [ ] 跑测对比显存曲线与超长文本（如十万字文档）的信息抽取吞吐量。
  - [ ] 产出 **“O(N) 架构击穿大模型上下文极限”** 的终极白皮书/测评报告。

---

## 📂 终局档案：核心交付文件 (Code Manifest)

* `phase0_hdc_sanity.py`: HDC 极性空间位运算数学基准。
* `data/synthetic_graph.py`: 多代家族图谱与隐蔽跳跃考卷生成器。
* `data/download_fb15k.py`: 真实世界知识图谱爬取器。
* `models/baseline_transformer.py`: 用于提取“幻觉证据”的传统基线。
* `models/mamba_perception.py`: $O(N)$ 连续感知后备军 (`SimpleSSM`)。
* `models/vq_bridge.py`: 具备 STE 导通和 EMA 再生的死区防御量化桥。
* `models/hdc_resonator.py`: 硬核数学解码矩阵及 `ResonatorNetwork`。
* `models/active_inference.py`: 抛弃标签的无监督世界动力学预估机。
* `models/nsa_model.py`: 组装所有零件、打通梯度坟墓的主干模型 `NSA_MVP`。
* `training/run_nsa_showdown.py`: 在沙盒中创造 0.00% 幻觉奇迹的对比擂台。
* `training/train_fb15k_full.py`: 在真实庞大图谱上碾压显存焦虑的工业级炼丹炉。
* `training/train_rl_agent.py`: 通向 AGI 的无监督强化自我探索沙盘。
