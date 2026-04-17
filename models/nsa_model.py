import torch
import torch.nn as nn
import sys
import os

from models.mamba_perception import SimpleSSM
from models.vq_bridge import EMAVectorQuantizer
from models.hdc_resonator import HDC_Math, ResonatorNetwork, ItemMemory

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False

class NSA_MVP(nn.Module):
    def __init__(self, vocab_size, d_model=64, d_state=16, hdc_dim=10000, enforce_simple=False):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.hdc_dim = hdc_dim
        
        # 1. Embedding Layer
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 2. Continuous Perception
        if HAS_MAMBA and not enforce_simple:
            # We are on Local Linux / GPU with Official Package
            print("[Info] Native CUDA Mamba-SSM Detected. Engaging hyper-drive on Local GPU.")
            self.ssm = Mamba(d_model=d_model, d_state=d_state, d_conv=4, expand=2)
            self.is_native_mamba = True
        else:
            # Fallback to pure Linear matrix flow for Apple MPS / CPU
            print("[Info] Native Mamba-SSM not found. Engaging pure PyTorch SimpleSSM substitute.")
            self.ssm = SimpleSSM(d_model=d_model, d_state=d_state)
            self.is_native_mamba = False
            
        # 3. Discrete Bridge (VQ Layer)
        # num_embeddings corresponds to the number of entities/relations
        self.vq = EMAVectorQuantizer(num_embeddings=vocab_size, embedding_dim=d_model)
        
        # 4. Symbol output head (Proxy Loss mapping)
        # Maps the VQ output directly back to logic symbols (Vocab) for Proxy Supervision
        self.logic_projection = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        """
        x: (batch, seq_len) sequence of raw entity IDs
        """
        # Embed
        emb = self.embedding(x) # (batch, seq_len, d_model)
        
        # Sense (SSM compression over sequence)
        if self.is_native_mamba:
            ssm_out = self.ssm(emb) # Official Mamba only returns outward sequence
        else:
            ssm_out, _ = self.ssm(emb) # SimpleSSM returns out, last_state
        
        # Quantize / Bridge (STE gradient passes through here)
        # Only quantize the Mamba features.
        quantized, vq_loss, enc_indices = self.vq(ssm_out)
        
        # Proxy supervision head
        logic_logits = self.logic_projection(quantized) # (batch, seq_len, vocab_size)
        
        # To run HDC logic natively, we would fetch ItemMemory vectors using enc_indices
        # but since HDC ops are forward-only, we just return the indices and let the
        # external logic executor handle it if we want to run Resonator.
        
        return logic_logits, vq_loss, enc_indices

if __name__ == "__main__":
    print("NSA-MVP Model Instantiated...")
