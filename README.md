# NSA

NSA 是一个神经符号架构实验仓库，目标是把连续序列编码、离散向量量化、超维计算和主动推断放进同一个原型系统里。当前代码重点验证 Mamba/SimpleSSM 感知层、EMA VQ Bridge、HDC Resonator、多跳图谱推理和主动学习流程。

## 当前状态

这是研究原型，不是通用问答系统。仓库已经包含合成图谱、FB15K-237 数据准备、Transformer baseline、NSA-MVP、RL 探索、Web-to-Graph 和 Ollama 辅助抽取等脚本。

旧文档中的“零幻觉”应理解为受控沙盒实验中的拒答机制演示：当 VQ 距离超过阈值时系统可以拒绝输出。它不是对开放域任务的通用保证。

## 架构概览

- `models/mamba_perception.py`：原生 Mamba 不可用时的 PyTorch `SimpleSSM` 回退。
- `models/vq_bridge.py`：带 EMA 更新、STE 梯度和 dead-code revival 的向量量化桥。
- `models/hdc_resonator.py`：超维 Item Memory、绑定/解绑和 Resonator 推理。
- `models/active_inference.py`：前向动力学与主动推断实验组件。
- `models/nsa_model.py`：Embedding、Mamba/SimpleSSM、VQ 和符号预测头组成的 `NSA_MVP`。
- `training/run_nsa_showdown.py`：合成图谱上的 NSA 与 baseline 对照实验。
- `training/train_fb15k_full.py`：FB15K-237 切片训练入口。
- `data/web_crawler.py` / `data/autonomous_learner.py`：网页到知识图谱的 POC 流程。

## 环境准备

```bash
conda env create -f environment.yml
conda activate nsa
```

如果在 Linux + CUDA 环境中需要原生 Mamba：

```bash
MAX_JOBS=1 pip install 'causal-conv1d>=1.2.0' mamba-ssm
```

没有原生 Mamba 时，核心模型会回退到 `SimpleSSM`。

## 推荐运行顺序

先跑 HDC 数学 sanity check：

```bash
python phase0_hdc_sanity.py
```

生成合成图谱并运行沙盒对照：

```bash
python data/synthetic_graph.py
python training/run_nsa_showdown.py
```

准备并训练 FB15K-237 切片：

```bash
python data/download_fb15k.py
python training/train_fb15k_full.py
```

强化学习探索：

```bash
python training/train_rl_agent.py
```

Web-to-Graph 相关脚本需要本地或兼容接口的 LLM 服务，仓库注释中默认偏向 Ollama/Qwen 类模型。

## 注意事项

- `data/synthetic/`、`data/fb15k237/` 等数据目录通常需要脚本生成或下载。
- 原生 `mamba-ssm` 对 CUDA、编译器和显存环境比较敏感；失败时先用 `SimpleSSM` 跑通逻辑。
- 拒答机制、HDC 推理和 Web-to-Graph 是多个不同实验线，阅读结果时不要混为同一个完整产品。

## 许可证

当前仓库未包含独立 `LICENSE` 文件。如需公开复用或分发，请先补充明确的开源许可证。
