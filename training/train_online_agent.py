import os
import sys
import json
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hdc_resonator import HDC_Math, ItemMemory

def inject_noise(vector, noise_level=0.2):
    """
    Simulate noise from a neural network (e.g., Mamba/VQ bridge imperfections)
    Flips a percentage of the bipolar bits.
    """
    mask = torch.rand(vector.shape) < noise_level
    noisy_vec = vector.clone()
    noisy_vec[mask] = noisy_vec[mask] * -1
    return noisy_vec

def main():
    print("=== NSA Phase 9.2: Online Knowledge Absorption ===")
    
    # 1. Load Extracted Facts from Phase 9.1
    data_path = os.path.join(os.path.dirname(__file__), '../data/synthetic/web_extracted_facts.json')
    if not os.path.exists(data_path):
        print(f"[Error] Could not find {data_path}. Please run Phase 9.1 first.")
        return
        
    with open(data_path, 'r', encoding='utf-8') as f:
        facts = json.load(f)
        
    print(f"Loaded {len(facts)} facts from Web Crawler.")
    
    # 2. Build Dynamic Vocabulary
    vocab = set()
    for s, r, o in facts:
        vocab.add(s)
        vocab.add(r)
        vocab.add(o)
        
    vocab_list = list(vocab)
    print(f"Discovered {len(vocab_list)} unique logical entities/relations.")
    
    # 3. Instantiate HDC Memory (The Neocortex / Hippocampus)
    HDC_DIM = 1000000
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Initializing 1,000,000-dimensional Hyperdimensional Space on {device}...")
    
    # Assign a random orthogonal bipolar vector to every single concept
    memory_bank = ItemMemory(vocab_list, dim=HDC_DIM, device=device)
    
    # Initialize the Global Memory Tensor (Bundled State)
    # This represents the entire worldview of the agent
    global_graph_memory = torch.zeros(HDC_DIM, dtype=torch.int32, device=device)
    
    # 4. Binding & Bundling (One-Shot Learning)
    print("\n--- Starting High-Speed HDC Folding (One-Shot Learning) ---")
    bound_facts = []
    for s, r, o in facts:
        vec_s = memory_bank.get_by_name(s)
        vec_r = memory_bank.get_by_name(r)
        vec_o = memory_bank.get_by_name(o)
        
        # Bind: Fact = S * R * O
        # In bipolar HDC, element-wise multiplication binds concepts together
        fact_vec = HDC_Math.bind(HDC_Math.bind(vec_s, vec_r), vec_o)
        bound_facts.append(fact_vec)
        
        print(f"  [FOLDED] {s} + {r} + {o} -> 1,000,000-D Tensor")
        
    # Bundle: Superposition of all facts into the global memory
    # Using the standard HDC bundle (majority vote over all facts)
    global_graph_memory = HDC_Math.bundle(bound_facts)
    print(f"\n[SUCCESS] Entire Knowledge Graph compressed into a single 1,000,000-D Tensor.")
    print(f"Global Memory Size: {global_graph_memory.element_size() * global_graph_memory.nelement() / 1024:.2f} KB")
    
    # 5. Sanity Check: Robust Retrieval against Neural Noise
    print("\n--- Anti-Hallucination Retrieval Test ---")
    
    # Test Query 1: Given Subject and Relation, find Object
    test_s = facts[0][0] # e.g., steve_jobs
    test_r = facts[0][1] # e.g., born_in
    target_o = facts[0][2] # e.g., san_francisco
    
    print(f"Test Query: {test_s} --[{test_r}]--> ? (Expected: {target_o})")
    
    vec_s = memory_bank.get_by_name(test_s)
    vec_r = memory_bank.get_by_name(test_r)
    
    # Form the query vector: Query = S * R
    clean_query = HDC_Math.bind(vec_s, vec_r)
    
    # Inject heavy noise to simulate a struggling Mamba network
    noise_level = 0.25 # 25% of bits corrupted!
    noisy_query = inject_noise(clean_query, noise_level=noise_level)
    print(f"[!] Injected {noise_level*100}% neural noise into the query vector.")
    
    # Unbind from Global Memory: Result ≈ Global_Memory * Query
    # Because Global_Memory = (S*R*O) + (S2*R2*O2) + ...
    # (S*R*O) * (S*R) = O (since S*S=1, R*R=1)
    raw_retrieval = HDC_Math.unbind(global_graph_memory, noisy_query)
    
    # Find closest match in the ItemMemory
    idx, retrieved_name = memory_bank.query(raw_retrieval)
    
    print(f"Retrieval Result: {retrieved_name}")
    if retrieved_name == target_o:
        print("\033[92m[PASS] Zero-Hallucination Retrieval Successful! The HDC space completely filtered the 25% neural noise.\033[0m")
    else:
        print("\033[91m[FAIL] Retrieval hallucinated or failed.\033[0m")

    # 6. Persistent Storage (Lifelong Learning)
    print("\n--- Saving Knowledge to Hard Drive ---")
    save_path = os.path.join(os.path.dirname(__file__), '../data/synthetic/nsa_brain.pt')
    
    brain_state = {
        'global_graph_memory': global_graph_memory,
        'vocab_list': vocab_list,
        'item_memory_tensor': memory_bank.memory
    }
    torch.save(brain_state, save_path)
    print(f"Brain state successfully saved to {save_path}!")
    print("Even if you shut down the computer, NSA will remember these facts forever.")

if __name__ == "__main__":
    main()
