import torch
import torch.nn as nn
import torch.nn.functional as F

class ForwardDynamics(nn.Module):
    def __init__(self, state_dim, action_dim=None):
        super().__init__()
        input_dim = state_dim + (action_dim if action_dim else 0)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, state_dim * 2),
            nn.LayerNorm(state_dim * 2),
            nn.ReLU(),
            nn.Linear(state_dim * 2, state_dim)
        )
        
    def forward(self, state, action=None):
        if action is not None:
            x = torch.cat([state, action], dim=-1)
        else:
            x = state
        return self.mlp(x)

class ActiveInferenceEngine:
    def __init__(self, state_dim, action_dim=None):
        self.dynamics = ForwardDynamics(state_dim, action_dim)
        
    def compute_free_energy(self, current_state, target_state, action=None):
        """
        MSE (Mean Squared Error) implementation of Pseudo Free Energy.
        Goal: Minimize surprise between predicted S_t+1 and actual S_t+1.
        """
        predicted_next = self.dynamics(current_state, action)
        
        # Loss represents the Free Energy (Surprise)
        free_energy = F.mse_loss(predicted_next, target_state)
        
        return free_energy, predicted_next

if __name__ == "__main__":
    print("--- Testing Active Inference Engine ---")
    engine = ActiveInferenceEngine(state_dim=64, action_dim=16)
    
    s_t = torch.randn(2, 64)
    a_t = torch.randn(2, 16)
    s_t1_real = torch.randn(2, 64)
    
    fe, s_t1_pred = engine.compute_free_energy(s_t, s_t1_real, a_t)
    
    print(f"Predicted State shape: {s_t1_pred.shape}")
    print(f"Free Energy (MSE): {fe.item():.4f}")
    assert fe.requires_grad, "Free Energy must support AutoGrad for upstream updates!"
    print("Test Passed: Dynamics model scales correctly and Loss carries grad fn.")
