import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSSM(nn.Module):
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        # A, B, C matrices for linear state space
        self.A = nn.Parameter(torch.randn(d_model, d_state, d_state) / d_state)
        self.B = nn.Parameter(torch.randn(d_model, d_state, 1) / d_state)
        self.C = nn.Parameter(torch.randn(d_model, 1, d_state) / d_state)
        
        self.delta = nn.Linear(d_model, d_model) # step size parameter
        
    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        Returns: (batch, seq_len, d_model), last_state: (batch, d_model, d_state)
        """
        batch, seq_len, _ = x.shape
        states = torch.zeros(batch, self.d_model, self.d_state, 1, device=x.device)
        outputs = []
        
        # pre-compute delta to speed up a bit
        deltas = F.softplus(self.delta(x)).unsqueeze(-1).unsqueeze(-1) # (batch, seq, d_model, 1, 1)
        
        # Expand A, B, C to batch sizes
        A_batch = self.A.unsqueeze(0).expand(batch, -1, -1, -1)
        B_batch = self.B.unsqueeze(0).expand(batch, -1, -1, -1)
        C_batch = self.C.unsqueeze(0).expand(batch, -1, -1, -1)
        
        for t in range(seq_len):
            u_t = x[:, t, :].unsqueeze(-1).unsqueeze(-1) # (batch, d_model, 1, 1)
            delta_t = deltas[:, t, :, :, :] # (batch, d_model, 1, 1)
            
            delta_A = delta_t * A_batch
            delta_B = delta_t * B_batch
            
            state_trans = torch.matmul(delta_A, states)
            states = states + state_trans + delta_B * u_t
            
            y_t = torch.matmul(C_batch, states).squeeze(-1).squeeze(-1) # (batch, d_model)
            outputs.append(y_t)
            
        out = torch.stack(outputs, dim=1)
        return out, states.squeeze(-1)

if __name__ == "__main__":
    print("--- Testing Simple SSM Mamba Subsitute ---")
    d_model = 64
    d_state = 16
    batch = 2
    seq_len = 10
    
    model = SimpleSSM(d_model, d_state)
    x = torch.randn(batch, seq_len, d_model)
    out, states = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Final States shape: {states.shape}")
    assert out.shape == x.shape, "Output shape mismatch!"
    print("Test Passed: Linear compression maps sequence correctly without shape issues.")
