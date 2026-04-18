# 🧠 NSA (Neuro-Symbolic Architecture)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

**NSA (Neuro-Symbolic Architecture)** 是一个革命性的通用人工智能（AGI）原型，旨在彻底解决大语言模型（LLM）的**幻觉（Hallucination）**问题。它通过将现代深度学习的**感知能力（Mamba/SSM）**与经典的**符号逻辑推理（Hyperdimensional Computing）**完美结合，实现了一个具备“绝对零幻觉”、“无损逻辑解释”以及“极低显存占用”的核心架构。

---

## 🚀 核心特性 (Key Features)

*   **🛡️ 绝对零幻觉 (Zero-Hallucination):** 引入 VQ 距离阈值拦截机制。当问题的逻辑向量落在知识边界之外时，模型会选择“拒答（Reject）”而非“胡编”，彻底杜绝误导性输出。
*   **⚡ $O(N)$ 线性缩放:** 核心感知层基于 **Mamba (State Space Model)**，处理超长序列时计算开销仅随长度线性增长，远优于 Transformer 的 $O(N^2)$。
*   **🧩 符号化翻译桥 (VQ-Bridge):** 使用带有 EMA 机制的矢量量化（Vector Quantization）技术，将连续的神经信号精准映射为离散的符号原型。
*   **🧠 超维逻辑推理 (HDC & Resonator):** 采用 10,000+ 维超维计算（HDC），利用高维空间的伪正交性实现毫秒级的符号解绑（Unbinding）与关系检索。
*   **🌊 自主冲浪学习 (Autonomous Learner):** 集成 Ollama/Qwen 前端，能够自动抓取维基百科网页，提取三元组事实并实时动态扩容大脑记忆库。
*   **🤖 主动推断 (Active Inference):** 基于自由能原理（Free Energy Principle），支持无监督环境下的强化学习（REINFORCE）自我探索。

---

## 📦 环境安装指南

由于本项目包含复杂的底层 CUDA/C++ 扩展（如 Mamba），建议在 Linux/macOS 环境下按照以下步骤操作，以防止内存溢出（OOM）。

### 1. 基础环境配置
使用项目提供的 `environment.yml` 创建 Conda 环境：
```bash
conda env create -f environment.yml
conda activate nsa
```

### 2. 安全编译 Mamba 组件 (仅限 Linux/GPU)
在编译 `mamba-ssm` 时，请限制 CPU 线程数以确保安全：
```bash
MAX_JOBS=1 pip install 'causal-conv1d>=1.2.0' mamba-ssm
```
*注：如果在 macOS (Apple Silicon) 或 CPU 环境运行，代码会自动回退至高性能的 `SimpleSSM` 模拟实现。*

---

## 📂 项目结构 (Repository Map)

```bash
nsa/
├── models/
│   ├── nsa_model.py          # [主架构] 串联感知、桥接、逻辑的主干
│   ├── mamba_perception.py   # [感知层] 基于 Mamba/SSM 的序列压缩
│   ├── vq_bridge.py          # [桥接层] 离散符号量化与直通估计器 (STE)
│   ├── hdc_resonator.py      # [逻辑层] 超维空间数学运算与解绑引擎
│   └── active_inference.py   # [推断层] 基于预测误差的动作决策机制
├── data/
│   ├── autonomous_learner.py # [探索者] 维基百科自主学习与知识摄取
│   ├── web_crawler.py        # [采集器] 网页信息抽取逻辑
│   ├── synthetic_graph.py    # [数据集] 合成复杂逻辑图谱生成器
│   └── download_fb15k.py     # [数据集] 工业级知识图谱下载脚本
├── training/
│   ├── run_nsa_showdown.py   # [擂台赛] NSA vs Transformer 零幻觉对比测试
│   ├── train_fb15k_full.py   # [大考] 真实世界大规模图谱训练
│   └── train_rl_agent.py     # [RL] 主动推断探索实验
└── eval/
    └── chat_with_nsa.py      # [应用] 与你的 NSA 大脑进行零幻觉对话
```

---

## 🛠️ 快速上手

### A. 零幻觉大对决 (Zero-Hallucination Showdown)
运行基准测试，观察 NSA 如何在多跳逻辑推断中击败传统 Transformer：
```bash
python training/run_nsa_showdown.py
```

### B. 让 AI 自主阅读维基百科
启动自主学习进程，让大脑在知识海洋中无限生长：
```bash
# 需开启 Ollama (qwen2.5:7b)
python data/autonomous_learner.py
```

### C. 与 NSA 大脑对话
在完成知识积累后，使用自然语言进行事实查询：
```bash
python eval/chat_with_nsa.py
```

---

## 📈 实验战报

根据 `eval/phase7_rl_report.md` 记录：
*   **收敛速度:** 仅需 40 Epochs，模型即可在无标签环境下通过 RL 达成 **~50%** 的逻辑准确率。
*   **安全性:** 在 `Full Benchmark` 测试中，NSA 达成了 **0.00%** 的幻觉率，所有未知知识均被安全拦截。
*   **效率:** 即使在 $V > 14,000$ 的真实图谱下，显存占用仍保持在极低水平，完全适应本地消费级显卡。

---

## 📜 许可协议
本项目基于 **MIT License** 开源。
