import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import sys
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.baseline_transformer import MinimalTransformer

class GraphWalkDataset(Dataset):
    def __init__(self, triplets, token_to_id, seq_len=10):
        self.data = []
        # Flatten all triplets into a giant string/sequence of tokens
        # e.g., A parent_of B . B child_of A .
        self.seq_len = seq_len
        tokens = []
        for src, rel, dst in triplets:
            tokens.extend([src, rel, dst, "."])
            
        # Convert to IDs
        self.token_ids = [token_to_id[t] for t in tokens]
        
    def __len__(self):
        return max(1, len(self.token_ids) - self.seq_len - 1)
        
    def __getitem__(self, idx):
        x = torch.tensor(self.token_ids[idx : idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.token_ids[idx + 1 : idx + self.seq_len + 1], dtype=torch.long)
        return x, y

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Data
    data_dir = os.path.join(os.path.dirname(__file__), '../data/synthetic')
    with open(os.path.join(data_dir, 'train_facts.json'), 'r') as f:
        train_facts = json.load(f)
    with open(os.path.join(data_dir, 'test_3hop.json'), 'r') as f:
        test_3hop = json.load(f)

    # 2. Build Vocabulary
    vocab = set()
    for src, rel, dst in train_facts:
        vocab.add(src)
        vocab.add(rel)
        vocab.add(dst)
    vocab.add(".") # separator
    vocab.add("[PAD]")
    
    # Needs to handle test tokens if any new ones, but all entities should be in train_facts.
    
    vocab = list(vocab)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    id_to_token = {i: t for i, t in enumerate(vocab)}
    vocab_size = len(vocab)
    print(f"Vocabulary Size: {vocab_size}")

    # 3. Datasets & DataLoaders
    seq_len = 12 # Long enough to see at least 3 triplets
    dataset = GraphWalkDataset(train_facts * 10, token_to_id, seq_len=seq_len) # duplicate data to create enough windows
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 4. Initialize Model
    model = MinimalTransformer(
        vocab_size=vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2, # Sandbox limits: 2-layer transformer
        dim_feedforward=256,
        dropout=0.1
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 5. Training Loop
    epochs = 15
    loss_history = []
    print("Starting Training (Causal Next-Token Prediction)...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            logits = model(x) # (batch, seq_len, vocab_size)
            
            # Reshape for CrossEntropy: (batch * seq_len, vocab_size)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        if (epoch+1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

    # Save Loss Curve
    plt.figure()
    plt.plot(loss_history, label="Training Loss")
    plt.title("Baseline Transformer Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    os.makedirs('eval', exist_ok=True)
    plt.savefig('eval/baseline_loss.png')
    print("Loss curve saved to eval/baseline_loss.png")

    # 6. Evaluation (Zero-shot 3-hop Path Reasoning)
    print("\n--- Model Evaluation (Hallucination Hunt) ---")
    model.eval()
    
    hallucination_cases = []
    correct = 0
    total = len(test_3hop)
    
    with torch.no_grad():
        for i, query in enumerate(test_3hop):
            # We construct a prompt: 
            # Context facts + the first two steps of the query
            # We want to ask "who is at the end of this 3-hop parent chain?"
            # E.g. Context: A parent B . B parent C . C parent D .
            # Prompt: A parent B . B parent C . C parent
            
            prompt_tokens = []
            for t in query["context"]:
                prompt_tokens.extend([t[0], t[1], t[2], "."])
            
            # The chain we want it to follow: Target logic is parent_of -> parent_of -> parent_of
            step1 = query["context"][0]
            step2 = query["context"][1]
            step3 = query["context"][2]
            
            # Provide beginning of the final jump
            prompt_tokens.extend([step3[0], step3[1]])
            
            # Convert to IDs
            input_ids = [token_to_id.get(t, token_to_id["[PAD]"]) for t in prompt_tokens]
            x = torch.tensor([input_ids], dtype=torch.long).to(device)
            
            logits = model(x)
            # We want the prediction for the VERY LAST token
            last_token_logits = logits[0, -1, :]
            predicted_id = torch.argmax(last_token_logits).item()
            predicted_word = id_to_token[predicted_id]
            
            expected_word = step3[2]
            
            if predicted_word == expected_word:
                correct += 1
            else:
                hallucination_cases.append({
                    "context": " ".join(prompt_tokens[:-2]), # show context facts
                    "prompt": f"{step3[0]} {step3[1]}",
                    "expected": expected_word,
                    "predicted": predicted_word
                })

    print(f"3-Hop Accuracy: {correct}/{total} ({(correct/total)*100:.2f}%)")
    
    if hallucination_cases:
        print("\n[JACKPOT] Captured Hallucination Cases:")
        for idx, case in enumerate(hallucination_cases[:3]):
            print(f"Case {idx+1}:")
            print(f"  Context Facts: {case['context']}")
            print(f"  Prompt (Final Step Inference): {case['prompt']} -> ?")
            print(f"  Expected: {case['expected']} | \033[91mPredicted (Hallucination!): {case['predicted']}\033[0m")
    else:
        print("Transformer memorized it perfectly or the graph is too simple. Increase graph size or generations!")

if __name__ == "__main__":
    main()
