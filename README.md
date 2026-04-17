# 🧠 NSA (Neuro-Symbolic Architecture) MVP

## 环境安装指南 (Environment Setup)

本项目包含复杂的底层 CUDA/C++ 扩展（如 Mamba），为了防止在使用 WSL 或性能有限的机器上编译时触发内存爆炸 (OOM Killer) 导致死机或断开连接，建议严格按照以下**两步法**进行环境配置：

### 第一步：安装核心基础依赖
首先使用预配置的 conda 环境文件安装绝大多数无需编译的基础科学库以及 CUDA 编译工具链：
```bash
conda env create -f environment.yml
conda activate nsa
```

### 第二步：安全编译原生 Mamba 组件
进入环境后，通过限制 CPU 编译线程数（`MAX_JOBS=1`）来缓慢但绝对安全地编译底层 SSM 状态空间模型代码。

*(注意：由于是单线程编译庞大的 C++ 代码，这一步可能会卡在终端持续 5 到 15 分钟，属正常现象，请耐心等待直到结束。)*

```bash
MAX_JOBS=1 pip install 'causal-conv1d>=1.2.0' mamba-ssm
```

---

如果你在没有 GPU 的机器上运行，或者不想等待漫长的编译，可以直接跳过第二步。项目代码（`models/nsa_model.py`）已经做好了自动回退（Fallback）机制，当检测不到原生 Mamba 时，会自动使用基于纯 PyTorch 实现的 `SimpleSSM` 来驱动架构运行。
