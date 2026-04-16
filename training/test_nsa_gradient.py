import os
import sys
import torch
import torch.nn as nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.nsa_model import NSA_MVP

def test_gradient_flow():
    print("=== Testing NSA-MVP Gradient Flow (The Proxy-Loss Bridge) ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    
    vocab_size = 50
    d_model = 64
    d_state = 16
    batch = 4
    seq_len = 5
    
    # Init central model
    model = NSA_MVP(vocab_size=vocab_size, d_model=d_model, d_state=d_state).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # Create fake prompt sequence and fake "target" logical sequence (Proxy Supervision)
    x = torch.randint(0, vocab_size, (batch, seq_len)).to(device)
    y_target = torch.randint(0, vocab_size, (batch, seq_len)).to(device) # The "God's View" correct path
    
    model.train()
    optimizer.zero_grad()
    
    print("\n[Action] Running Forward Pass...")
    logic_logits, vq_loss, enc_indices = model(x)
    
    # Calculate Proxy Loss
    ce_loss = criterion(logic_logits.reshape(-1, vocab_size), y_target.reshape(-1))
    total_loss = ce_loss + vq_loss
    
    print(f"CrossEntropy Proxy Loss: {ce_loss.item():.4f}")
    print(f"VQ Commitment Loss: {vq_loss.item():.4f}")
    
    print("\n[Action] Running Backward Pass (Crossing the Discrete Wall)...")
    total_loss.backward()
    
    # Inspect gradients deep in the Mamba layer to verify STE penetration
    mamba_A_grad_sum = torch.sum(torch.abs(model.ssm.A.grad)).item()
    emb_grad_sum = torch.sum(torch.abs(model.embedding.weight.grad)).item()
    
    print(f"Gradient reach at Mamba Core (A Matrix): {mamba_A_grad_sum:.4f}")
    print(f"Gradient reach at Input Embedding: {emb_grad_sum:.4f}")
    
    if mamba_A_grad_sum > 0 and emb_grad_sum > 0:
        print("\n\033[92m[SUCCESS]\033[0m The 'Gradient Tomb' has been bypassed! Gradients successfully penetrated the VQ discrete wall back to the continuous perception layer.")
    else:
        print("\n\033[91m[FAILURE]\033[0m Gradients are ZERO! The discrete wall blocked the signal.")
        
if __name__ == "__main__":
    test_gradient_flow()
