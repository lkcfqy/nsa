# 🧠 NSA (Neuro-Symbolic Architecture)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> "Bridging the gap between continuous perception and discrete reasoning for a hallucination-free future."

**NSA (Neuro-Symbolic Architecture)** 是一个实验性的前沿人工智能架构，旨在解决传统大语言模型（LLM）的**幻觉（Hallucination）**和**算力消耗**问题。它通过将 **Mamba (感知)** 带来的高效时序压缩与 **HDC (超维计算)** 结合，配合 **VQ-Bridge** 进行符号化映射，实现极低显存下的强逻辑防守。

---

## 🎨 架构可视化 (Architecture)

```mermaid
graph TD
    subgraph "Perception Layer (Continuous)"
        A["Raw Entity IDs"] --> B["Embedding Space"]
        B -->|O_N Scaling| C["Mamba/SimpleSSM"]
        C --> D["Continuous State Vector O_t"]
    end

    subgraph "Bridge Layer (Discrete)"
        D -->|Vector Quantization| E{"VQ Bridge (EMA)"}
        E -->|Distance > Threshold| F["🚫 REJECT (Zero-Hallucination)"]
        E -->|Match Found| G["Discrete Symbol Identifiers"]
    end

    subgraph "Reasoning Layer (Neuro-Symbolic)"
        G --> H["HDC Item Memory 10,000D"]
        H --> I["HDC Resonator Network"]
        I -->|Iterative Unbinding| J["Final Logical Prediction"]
    end

    style C fill:#4CAF50,stroke:#333,stroke-width:2px,color:#fff
    style E fill:#FF9800,stroke:#333,stroke-width:2px,color:#fff
    style I fill:#2196F3,stroke:#333,stroke-width:2px,color:#fff
    style F fill:#F44336,stroke:#333,stroke-width:2px,color:#fff
```

---

## 🚀 核心特性与模块解析 (Module Deep Dive)

*   **🛡️ `vq_bridge.py`: 零幻觉拦截网 (Zero-Hallucination via Metric Rejection)**
    > **设计哲学**: 与其让模型胡编乱造，不如利用生成向量到已知 Codebook 的欧氏距离作为置信度。当向量偏离知识流形过远时，直接触发“拒答”。包含 Dead-Code 唤醒机制。
*   **⚡ `mamba_perception.py`: $O(N)$ 线性感知 (Linear Perception)**
    > **算法原理**: 使用线性状态空间模型 (SSM)。规避了 Transformer $O(N^2)$ 的注意力矩阵，利用 `SimpleSSM` 模拟连续信号的离散吸收。
*   **🧠 `hdc_resonator.py`: 超维逻辑网络 (Hyperdimensional Resonator)**
    > **算法原理**: 大脑不使用浮点矩阵运算，而是高维伪正交空间的结合与解绑（Bind & Unbind）。通过 10,000维 Bipolar Vectors，提供精确的离散逻辑推演。
*   **🧩 `nsa_model.py`: 结构中枢 (The Core Backbone)**
    > 将连续编码器与离散 VQ 结合，并通过 Proxy Supervision 强化模型收敛。

## 📦 极致快速上手 (Frictionless Quickstart)

> [!CAUTION]
> 本项目包含 Mamba 底层 CUDA 编译，若在无 GPU 配置下运行，系统将自动回退至 CPU SimpleSSM。

**1. 基础环境配置**
```bash
conda env create -f environment.yml
conda activate nsa
```

**2. 安全编译 Mamba (仅 Linux/GPU)**
```bash
MAX_JOBS=1 pip install 'causal-conv1d>=1.2.0' mamba-ssm
```

**3. 进行零幻觉大对决 (Run NSA Showdown)**
```bash
# 启动对决测试，验证 VQ-Bridge 的抗幻觉机制
python training/run_nsa_showdown.py
```

## 🌊 生命周期与工作流 (Lifecycle Workflow)

1. **Information Ingestion**:  文本序列通过 Embedding 进入 `SimpleSSM`。
2. **State Condensation**: SSM 将上下文压缩成恒定维度的隐表示。
3. **Symbolic Quantization**: `VQ-Bridge` 强行将隐状态拉扯回已知的离散知识空间（Codebook）。
4. **Resonator Inference**: HDC 网络进行多跳解绑推断。
5. **Safe Output**: 若距离过远触发阻断；若正常则输出精确符号。

---

> Created following **Antigravity Project Audit & README Update SOP** 🛸
