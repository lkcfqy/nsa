import os
import sys
import json
import re
import glob
import torch
import ollama

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hdc_resonator import HDC_Math, ItemMemory

def load_brain_state():
    data_dir = os.path.join(os.path.dirname(__file__), '../data/synthetic')
    dict_path = os.path.join(data_dir, 'nsa_dict.pt')
    
    if not os.path.exists(dict_path):
        print(f"[Fatal] Dict not found at {dict_path}. Please run Phase 9.2 / 9.6 init first.")
        sys.exit(1)
        
    print("[System] Waking up NSA Brain (Multi-Chunk Mode)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dict_state = torch.load(dict_path, map_location=device, weights_only=False)
        
    vocab_list = dict_state['vocab_list']
    item_mem_tensor = dict_state['item_memory_tensor']
    
    HDC_DIM = item_mem_tensor.shape[1]
    memory_bank = ItemMemory(vocab_list, dim=HDC_DIM, device=device)
    memory_bank.memory = item_mem_tensor
    
    # Load all chunks
    chunk_paths = glob.glob(os.path.join(data_dir, 'nsa_brain_chunk_*.pt'))
    if not chunk_paths:
        print("[Fatal] No memory chunks found.")
        sys.exit(1)
        
    chunks = []
    for cp in chunk_paths:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = torch.load(cp, map_location=device, weights_only=False)
            chunks.append((cp, state['global_graph_memory'], state.get('fact_count', 0)))
            
    print(f"[System] Brain awake. Loaded {len(vocab_list)} concepts and {len(chunks)} memory chunks.")
    return chunks, memory_bank, vocab_list

def parse_question_with_llm(question, vocab_list, model_name="qwen2.5:7b"):
    prompt = f"""
    You are an expert NLP parser. The user asks a question about an entity.
    Translate their question into a strict JSON array: ["Subject", "Relation"]
    Use lower_snake_case for the output.
    
    CRITICAL RULE: You MUST ONLY use words from this exact vocabulary list for both the Subject and the Relation. Do not invent new words.
    Vocabulary: {vocab_list}
    
    Example: 
    User: Where was Steve Jobs born?
    Output: ["steve_jobs", "born_in"]
    
    User: Who fired Steve Jobs?
    Output: ["steve_jobs", "fired_by"]
    
    User Question: {question}
    Output:
    """
    try:
        res = ollama.chat(model=model_name, messages=[{'role': 'user', 'content': prompt}])
        content = res['message']['content']
        match = re.search(r'\[\s*".*?"\s*,\s*".*?"\s*\]', content, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return None
    except Exception as e:
        print(f"[Error in Parser] {e}")
        return None

def generate_answer_with_llm(question, truth_triple, model_name="qwen2.5:7b"):
    prompt = f"""
    You are the voice of an advanced AI. 
    The user asked: "{question}"
    Your internal logic engine has computed the ABSOLUTE TRUTH to be: {truth_triple[0]} -> {truth_triple[1]} -> {truth_triple[2]}
    
    Answer the user naturally, fluently, and politely based ONLY on this truth. Do not hallucinate any extra facts.
    Respond in Chinese.
    """
    try:
        res = ollama.chat(model=model_name, messages=[{'role': 'user', 'content': prompt}])
        return res['message']['content']
    except Exception as e:
        return f"[System Error] {e}"

def chat_loop():
    print("=====================================================")
    print("   NSA Dual-Agent MVP (Multi-Chunk Parallel Recall)  ")
    print("=====================================================")
    
    chunks, memory_bank, vocab_list = load_brain_state()
    model = "qwen2.5:7b"
    
    print("\n[System] Type 'exit' or 'quit' to leave.")
    while True:
        try:
            user_input = input("\nUser 👤: ").strip()
        except EOFError:
            break
            
        if user_input.lower() in ['exit', 'quit']:
            break
        if not user_input:
            continue
            
        print("[Translator 👂] Parsing question...")
        parsed = parse_question_with_llm(user_input, vocab_list, model)
        
        if not parsed or len(parsed) != 2:
            print("[NSA Brain 🧠] [REJECT] I could not parse the logical intent of your question.")
            continue
            
        subject, relation = parsed
        print(f"[System Log] Parsed Logic: [{subject}, {relation}, ?]")
        
        if subject not in vocab_list or relation not in vocab_list:
            print(f"\033[93m[NSA Brain 🧠] [REJECT] Sorry, the concepts '{subject}' or '{relation}' are outside my knowledge boundaries. I refuse to hallucinate an answer.\033[0m")
            continue
            
        print(f"[NSA Brain 🧠] Parallel HDC retrieval across {len(chunks)} chunks...")
        vec_s = memory_bank.get_by_name(subject)
        vec_r = memory_bank.get_by_name(relation)
        query_vec = HDC_Math.bind(vec_s, vec_r)
        
        best_obj = None
        best_score = -999
        best_chunk_name = ""
        
        for cp, global_memory, count in chunks:
            raw_result = HDC_Math.unbind(global_memory, query_vec)
            idx, obj_name, score = memory_bank.query_with_score(raw_result)
            if score > best_score:
                best_score = score
                best_obj = obj_name
                best_chunk_name = os.path.basename(cp)
                
        truth = (subject, relation, best_obj)
        print(f"\033[92m[System Log] Absolute Truth Retrieved: {truth} (Confidence: {best_score:.3f} from {best_chunk_name})\033[0m")
        
        print("[Translator 👄] Generating natural response...")
        final_answer = generate_answer_with_llm(user_input, truth, model)
        
        print(f"\nNSA 🤖: \033[96m{final_answer}\033[0m")

if __name__ == "__main__":
    chat_loop()
