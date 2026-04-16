import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """x input shape: (seq_len, batch_size, d_model)"""
        x = x + self.pe[:x.size(0)]
        return x

class MinimalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=3, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Decoder (Causal)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        # Using Encoder to simulate Decoder-only by applying causal mask
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        
        # Classification Head
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src):
        """
        src: (batch_size, seq_len)
        """
        # Embed and scale
        src_emb = self.embedding(src) * math.sqrt(self.d_model)
        
        # Positional Encoding requires (seq_len, batch, d_model) by default if batch_first=False
        # Our transformer is batch_first=True, so PosEncoder needs handling
        src_emb = src_emb.transpose(0, 1) # (seq_len, batch_size, d_model)
        src_emb = self.pos_encoder(src_emb)
        src_emb = src_emb.transpose(0, 1) # back to (batch_size, seq_len, d_model)
        
        # Causal mask to predict next token realistically
        seq_len = src.size(1)
        mask = self.generate_square_subsequent_mask(seq_len).to(src.device)
        
        output = self.transformer(src_emb, mask=mask, is_causal=True)
        logits = self.fc_out(output)
        
        return logits
