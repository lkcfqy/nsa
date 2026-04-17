import os
import sys
import json
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hdc_resonator import HDC_Math, ItemMemory

def inject_noise(vector, noise_level=0.2):
    mask = torch.rand(vector.shape) < noise_level
    noisy_vec = vector.clone()
    noisy_vec[mask] = noisy_vec[mask] * -1
    return noisy_vec

def main():
    print("=== NSA Phase 9.6: Multi-Chunk Initialization ===")
    
    data_path = os.path.join(os.path.dirname(__file__), '../data/synthetic/web_extracted_facts.json')
    if not os.path.exists(data_path):
        print(f"[Error] Could not find {data_path}.")
        return
        
    with open(data_path, 'r', encoding='utf-8') as f:
        facts = json.load(f)
        
    vocab = set()
    for s, r, o in facts:
        vocab.add(s)
        vocab.add(r)
        vocab.add(o)
        
    vocab_list = list(vocab)
    
    HDC_DIM = 100000
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Initializing {HDC_DIM}-dimensional Hyperdimensional Space on {device}...")
    
    memory_bank = ItemMemory(vocab_list, dim=HDC_DIM, device=device)
    global_graph_memory = torch.zeros(HDC_DIM, dtype=torch.int32, device=device)
    
    bound_facts = []
    for s, r, o in facts:
        vec_s = memory_bank.get_by_name(s)
        vec_r = memory_bank.get_by_name(r)
        vec_o = memory_bank.get_by_name(o)
        fact_vec = HDC_Math.bind(HDC_Math.bind(vec_s, vec_r), vec_o)
        bound_facts.append(fact_vec)
        print(f"  [FOLDED] {s} + {r} + {o}")
        
    global_graph_memory = HDC_Math.bundle(bound_facts)
    fact_count = len(facts)
    
    # Save Dict
    dict_path = os.path.join(os.path.dirname(__file__), '../data/synthetic/nsa_dict.pt')
    torch.save({
        'vocab_list': vocab_list,
        'item_memory_tensor': memory_bank.memory
    }, dict_path)
    
    # Save Chunk 0
    chunk_path = os.path.join(os.path.dirname(__file__), '../data/synthetic/nsa_brain_chunk_0.pt')
    torch.save({
        'global_graph_memory': global_graph_memory,
        'fact_count': fact_count
    }, chunk_path)
    
    print("\n[SUCCESS] Initialization complete. Created nsa_dict.pt and nsa_brain_chunk_0.pt")

if __name__ == "__main__":
    main()
