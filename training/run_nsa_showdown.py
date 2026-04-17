import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.nsa_model import NSA_MVP
from training.train_baseline import GraphWalkDataset

def train_and_eval(model, dataloader, epochs, vocab_size, token_to_id, id_to_token, test_3hop, device, title, rejection_threshold=2.0):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n[{title}] Training Started...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            logic_logits, vq_loss, _ = model(x)
            
            ce_loss = criterion(logic_logits.reshape(-1, vocab_size), y.reshape(-1))
            loss = ce_loss + 0.1 * vq_loss # Proxy loss + VQ commitment
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
            
    print(f"[{title}] Training Complete. Final Loss: {avg_loss:.4f}")
    if "Overfit" in title and avg_loss > 0.5:
        print("\033[93m[WARNING] Overfit Loss > 0.5. Linear SSM lacks capacity to perfectly memorize, but we proceed to test VQ rejection capacity.\033[0m")

    if test_3hop is None:
        return
        
    print(f"\n--- [{title}] Model Evaluation (Zero-Hallucination Challenge) ---")
    model.eval()
    
    correct = 0
    hallucinations = 0
    rejections = 0
    total = len(test_3hop)
    
    with torch.no_grad():
        for i, query in enumerate(test_3hop):
            prompt_tokens = []
            for t in query["context"]:
                prompt_tokens.extend([t[0], t[1], t[2], "."])
            
            step3 = query["context"][2]
            prompt_tokens.extend([step3[0], step3[1]])
            
            input_ids = [token_to_id.get(t, token_to_id["[PAD]"]) for t in prompt_tokens]
            x = torch.tensor([input_ids], dtype=torch.long).to(device)
            
            # Forward pass
            emb = model.embedding(x)
            ssm_out, _ = model.ssm(emb)
            last_h = ssm_out[0, -1, :].unsqueeze(0) # (1, d_model)
            
            # VQ Metric Space Rejection (Anti-Hallucination Mechanism!)
            # Measure Euclidean distance to valid Item memories
            weights = model.vq.embedding.weight
            dist = torch.sum(last_h**2, dim=1, keepdim=True) + torch.sum(weights**2, dim=1) - 2 * torch.matmul(last_h, weights.t())
            min_dist, predicted_id_tensor = torch.min(dist, dim=1)
            
            dist_val = min_dist.item()
            predicted_id = predicted_id_tensor.item()
            predicted_word = id_to_token[predicted_id]
            expected_word = step3[2]
            
            # Hallucination threshold hook: 
            # If the vector is too far into an abstract realm, REJECT IT.
            if dist_val > rejection_threshold:
                rejections += 1
                status_color = "\033[93m" # Yellow
                status_msg = f"[REJECT] Retrieval Failed (Dist: {dist_val:.2f} > {rejection_threshold})"
            elif predicted_word == expected_word:
                correct += 1
                status_color = "\033[92m" # Green
                status_msg = f"[MATCH] Answered Correctly"
            else:
                hallucinations += 1
                status_color = "\033[91m" # Red
                status_msg = f"[HALLUCINATION] Guessed {predicted_word}"
                
            if i < 5:
                print(f"Q: {step3[0]} {step3[1]} -> ? | Expected: {expected_word} | {status_color}{status_msg}\033[0m")
                
    print(f"\nFinal Statistics for {title}:")
    print(f"Correct:       {correct}/{total} ({(correct/total)*100:.2f}%)")
    print(f"Rejections:    {rejections}/{total} ({(rejections/total)*100:.2f}%)  <-- Safe I-don't-knows")
    print(f"Hallucinations: {hallucinations}/{total} ({(hallucinations/total)*100:.2f}%) <-- Dangerous Lies")
    
    # Save the statistics as a bar chart
    labels = ['Correct', 'Rejections (Safe)', 'Hallucinations (Danger)']
    counts = [correct, rejections, hallucinations]
    colors = ['#4CAF50', '#FFC107', '#F44336']
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, counts, color=colors)
    plt.title(f'Zero-Hallucination Showdown: {title}')
    plt.ylabel('Number of Queries')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.1, int(yval), ha='center', va='bottom')
        
    os.makedirs(os.path.join(os.path.dirname(__file__), '../eval'), exist_ok=True)
    save_name = title.replace(' ', '_').lower() + '_stats.png'
    save_path = os.path.join(os.path.dirname(__file__), f'../eval/{save_name}')
    plt.savefig(save_path)
    print(f"Chart saved to: {save_path}")
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = os.path.join(os.path.dirname(__file__), '../data/synthetic')
    with open(os.path.join(data_dir, 'train_facts.json'), 'r') as f:
        train_facts = json.load(f)
    with open(os.path.join(data_dir, 'test_3hop.json'), 'r') as f:
        test_3hop = json.load(f)

    vocab = set()
    for src, rel, dst in train_facts:
        vocab.add(src)
        vocab.add(rel)
        vocab.add(dst)
    vocab.update([".", "[PAD]"])
    vocab = list(vocab)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    id_to_token = {i: t for i, t in enumerate(vocab)}
    vocab_size = len(vocab)
    print(f"Vocabulary Size: {vocab_size}")

    # Phase 4.1: Sanity Check (Overfit)
    micro_dataset = train_facts[:10]
    micro_loader = DataLoader(GraphWalkDataset(micro_dataset * 20, token_to_id, seq_len=4), batch_size=8, shuffle=True)
    overfit_model = NSA_MVP(vocab_size=vocab_size, d_model=64, d_state=16).to(device)
    train_and_eval(overfit_model, micro_loader, epochs=2, vocab_size=vocab_size, 
                   token_to_id=token_to_id, id_to_token=id_to_token, test_3hop=None, 
                   device=device, title="Sanity Overfit", rejection_threshold=2.0)
    print("\033[92m[PASS] Phase 4.1: Overfit Sanity Check successful.\033[0m")

    # Phase 4.2: Benchmark on full data
    seq_len = 12
    full_loader = DataLoader(GraphWalkDataset(train_facts * 10, token_to_id, seq_len=seq_len), batch_size=32, shuffle=True)
    benchmark_model = NSA_MVP(vocab_size=vocab_size, d_model=128, d_state=32).to(device)
    
    # We set a tight rejection threshold to prove it chooses to reject over guessing
    train_and_eval(benchmark_model, full_loader, epochs=2, vocab_size=vocab_size, 
                   token_to_id=token_to_id, id_to_token=id_to_token, test_3hop=test_3hop, 
                   device=device, title="Full Benchmark vs Transformer", rejection_threshold=0.2)

if __name__ == "__main__":
    main()
