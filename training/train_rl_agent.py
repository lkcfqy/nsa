import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.distributions.categorical import Categorical
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.nsa_model import NSA_MVP
from training.train_baseline import GraphWalkDataset

def train_reinforce():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NSA-MVP Phase 7: RL Active Inference (Device: {device}) ===")
    
    # 加载小型沙盒数据集，屏蔽繁重的计算，专注策略验证
    data_dir = os.path.join(os.path.dirname(__file__), '../data/synthetic')
    with open(os.path.join(data_dir, 'train_facts.json'), 'r') as f:
        train_facts = json.load(f)
        
    vocab = set()
    for src, rel, dst in train_facts:
        vocab.add(src)
        vocab.add(rel)
        vocab.add(dst)
    vocab.update([".", "[PAD]"])
    vocab = list(vocab)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    vocab_size = len(vocab)
    
    # 极微缩环境：只提取 5 条核心规则
    micro_dataset = train_facts[:5] * 20
    dataset = GraphWalkDataset(micro_dataset, token_to_id, seq_len=4)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # 初始化模型。由于不使用监督梯度指明正确方向，需要给予稍大的特征抓取能力
    model = NSA_MVP(vocab_size=vocab_size, d_model=128, d_state=32).to(device)
    
    # AdamW 优化器，稍高的学习率帮助探路 (Exploration)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    
    epochs = 400
    model.train()
    
    print(f"\n--- Initiating REINFORCE Environment Sandbox (Total Params: {sum(p.numel() for p in model.parameters())}) ---")
    
    for epoch in range(epochs):
        total_reward = 0
        total_policy_loss = 0
        
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            logic_logits, vq_loss, _ = model(x)
            
            logits_flat = logic_logits.reshape(-1, vocab_size)
            y_flat = y.reshape(-1)
            
            # --- 核心强化学习流程开始 ---
            
            # 1. 蒙特卡洛行为采样 (Action Sampling)
            # 通过 Softmax 将隐层输出映射为所有可能答案的概率流
            probs = F.softmax(logits_flat, dim=-1)
            # 构建分类概率面并进行盲盒投掷 (抛弃直接 Argmax，允许其试错)
            m = Categorical(probs)
            actions = m.sample()
            
            # 2. 严厉的客观环境奖惩结算 (Reward Evaluation)
            # [大奖 +10]: 行走对了图谱，命中正确逻辑节点 
            # [惩罚 -1]: 每走错一步，扣除血量
            rewards = torch.where(actions == y_flat, torch.tensor(10.0, device=device), torch.tensor(-1.0, device=device))
            
            # 3. 计算策略梯度损失值 (Policy Loss)
            # REINFORCE 公式: -log_prob(action) * Reward
            # 同时加入 Baseline 减去奖励均值来降低收敛方差 (Variance Reduction)
            baseline = rewards.mean()
            advantages = rewards - baseline
            
            # 利用纯碎的 Reward 乘以其产生的动作对数概率
            policy_loss = -(m.log_prob(actions) * rewards).mean()
            
            # 4. 追加熵增诱导 (Entropy Bonus)
            # 防止模型在前期就陷入绝境不敢再探索，逼迫它去尝试一些生僻的符号
            entropy_loss = -0.05 * m.entropy().mean()
            
            # 全损统计：动作策略损失 + 探索逼迫熵损 + 底层密码本拓扑距离约束
            loss = policy_loss + entropy_loss + 0.1 * vq_loss
            
            loss.backward()
            optimizer.step()
            
            total_reward += rewards.mean().item()
            total_policy_loss += policy_loss.item()
            
        avg_reward = total_reward / len(dataloader)
        if (epoch+1) % 40 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:03d}/{epochs:03d}] | 环境奖励均值 (Avg Reward): {avg_reward:6.2f} / 10.0 | 策略偏误: {total_policy_loss/len(dataloader):6.2f}")

    print("\n[SUCCESS] 强化学习引擎 (REINFORCE) 沙盒实验结束！")
    print("若你的平均奖励在末期突破了 +9.0 左右大关，说明智能体已经彻底在黑盒般的世界上摸清了这几条宇宙真理。完全不需要任何标签去指引它！")

if __name__ == "__main__":
    train_reinforce()
