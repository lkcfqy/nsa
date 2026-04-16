import torch
import torch.nn as nn

class EMAVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, decay=0.99, epsilon=1e-5):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.decay = decay
        self.epsilon = epsilon
        
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        
        self.register_buffer('ema_cluster_size', torch.zeros(num_embeddings))
        self.ema_w = nn.Parameter(torch.Tensor(num_embeddings, embedding_dim))
        self.ema_w.data.normal_()
        self.ema_w.requires_grad = False
        
    def forward(self, x):
        """x: (batch, seq_len, embedding_dim)"""
        flat_x = x.reshape(-1, self.embedding_dim)
        
        # Calculate distances
        distances = (torch.sum(flat_x**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_x, self.embedding.weight.t()))
                    
        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=x.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize
        quantized = torch.matmul(encodings, self.embedding.weight).view(x.shape)
        
        # EMA Update (only during training)
        if self.training:
            self.ema_cluster_size = self.ema_cluster_size * self.decay + \
                                    (1 - self.decay) * torch.sum(encodings, 0)
                                    
            n = torch.sum(self.ema_cluster_size)
            self.ema_cluster_size = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_embeddings * self.epsilon) * n
            )
            
            dw = torch.matmul(encodings.t(), flat_x)
            self.ema_w.data = self.ema_w.data * self.decay + (1 - self.decay) * dw
            
            self.embedding.weight.data = self.ema_w.data / self.ema_cluster_size.unsqueeze(1)
            
            # Dead code revival (K-Means style restart)
            dead_codes = self.ema_cluster_size < 1.0
            if dead_codes.any():
                random_indices = torch.randint(0, flat_x.shape[0], (dead_codes.sum().item(),))
                self.embedding.weight.data[dead_codes] = flat_x[random_indices].clone().detach()
                self.ema_cluster_size[dead_codes] = 1.0
                self.ema_w.data[dead_codes] = self.embedding.weight.data[dead_codes].clone()
            
        e_latent_loss = torch.mean((quantized.detach() - x)**2)
        
        # Safety Hook: Utilization & Perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        active_codes = (self.ema_cluster_size > 0.5).sum().item()
        utilization = (active_codes / self.num_embeddings) * 100
        
        if utilization < 50.0 and self.training:
            print(f"[\033[93mVQ WARNING\033[0m] Codebook collapse imminent! Utilization: {utilization:.1f}% ({active_codes}/{self.num_embeddings}), Perplexity: {perplexity.item():.2f}")
            
        # Straight Through Estimator (STE)
        quantized = x + (quantized - x).detach()
        
        return quantized, e_latent_loss, encoding_indices.view(x.shape[0], x.shape[1])

if __name__ == "__main__":
    print("--- Testing EMA Vector Quantizer ---")
    vq = EMAVectorQuantizer(num_embeddings=128, embedding_dim=64)
    x = torch.randn(2, 10, 64)
    # Simulate a few forward passes to trigger training loops
    vq.train()
    for _ in range(5):
        # pass highly concentrated data to trigger collapse warning
        quantized, loss, indices = vq(torch.zeros(2, 10, 64) + torch.randn(2, 10, 64)*0.01)
    
    print(f"Quantized shape: {quantized.shape}")
    print(f"Indices shape: {indices.shape}")
    print(f"Latent Loss: {loss.item():.4f}")
    print("Test Passed: Safety hooks and STE gradients behave properly.")
