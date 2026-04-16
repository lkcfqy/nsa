import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.nsa_model import NSA_MVP

class FB15kDataset(Dataset):
    def __init__(self, edges, token_to_id, seq_len=4):
        self.edges = edges
        self.token_to_id = token_to_id
        self.seq_len = seq_len
        self.pad_id = token_to_id.get("[PAD]", 0)

    def __len__(self):
        return len(self.edges)

    def __getitem__(self, idx):
        edge = self.edges[idx]
        tokens = [edge[0], edge[1], edge[2], "."]
        input_ids = [self.token_to_id.get(t, self.pad_id) for t in tokens]
        # In an autoregressive logic task, x is first 3 tokens, y is the target
        x = torch.tensor(input_ids[:-1], dtype=torch.long)
        y = torch.tensor(input_ids[1:], dtype=torch.long)
        return x, y

def main():
    print("=== NSA-MVP Industrial Scale-up on Official FB15K-237 ===")
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Hardware Accelerators Bound: {device}")
    
    # 1. Load Data
    data_dir = os.path.join(os.path.dirname(__file__), '../data/fb15k237')
    with open(os.path.join(data_dir, 'fb15k_30k_slice.json'), 'r') as f:
        graph_edges = json.load(f)
        
    vocab = set()
    for edge in graph_edges:
        vocab.add(edge[0])
        vocab.add(edge[1])
        vocab.add(edge[2])
    vocab.update([".", "[PAD]"])
    vocab = list(vocab)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    
    vocab_size = len(vocab)
    print(f"Total Unique Logical Entities/Relationships: {vocab_size}")
    
    # 2. Build Colab-Scale Model
    # Here we increase parameters! d_model=256, d_state=64
    model = NSA_MVP(vocab_size=vocab_size, d_model=256, d_state=64).to(device)
    
    # 3. Create DataLoader suitable for T4 VRAM
    dataset = FB15kDataset(graph_edges, token_to_id)
    # Batch size 128 is easily handled by Mamba on a T4 GPU
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    epochs = 5
    model.train()
    print("Initiating Training Phase...")
    
    for epoch in range(epochs):
        total_loss = 0
        for i, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            logic_logits, vq_loss, _ = model(x)
            ce_loss = criterion(logic_logits.reshape(-1, vocab_size), y.reshape(-1))
            
            loss = ce_loss + 0.1 * vq_loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            if i % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {i} | Loss: {loss.item():.4f}")
                
        print(f"Epoch {epoch+1} Complete | Average Loss: {total_loss / len(dataloader):.4f}")
        
    print("\n[SUCCESS] Large scale training completed without VRAM OOM!")
    print("Model is ready for Deep Resonator Rejection Extraction!")

if __name__ == "__main__":
    main()
