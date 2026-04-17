import os
import sys
import json
import re
import torch
import ollama

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hdc_resonator import HDC_Math, ItemMemory

def load_brain_state():
    brain_path = os.path.join(os.path.dirname(__file__), '../data/synthetic/nsa_brain.pt')
    if not os.path.exists(brain_path):
        print(f"[Fatal] Brain state not found at {brain_path}. Please run Phase 9.2 first.")
        sys.exit(1)
        
    print("[System] Waking up NSA Brain...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = torch.load(brain_path, map_location=device, weights_only=False)
    
    global_memory = state['global_graph_memory']
    vocab_list = state['vocab_list']
    item_mem_tensor = state['item_memory_tensor']
    
    # Reconstruct ItemMemory
    memory_bank = ItemMemory(vocab_list, dim=global_memory.shape[0], device=device)
    memory_bank.memory = item_mem_tensor # Overwrite with saved tensor
    
    print(f"[System] Brain awake. Loaded {len(vocab_list)} concepts into Hippocampus.")
    return global_memory, memory_bank, vocab_list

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
    print("   NSA Dual-Agent MVP (Web-to-Graph Chat Interface)  ")
    print("=====================================================")
    
    global_memory, memory_bank, vocab_list = load_brain_state()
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
            
        print("[NSA Brain 🧠] Calculating HDC vector retrieval...")
        vec_s = memory_bank.get_by_name(subject)
        vec_r = memory_bank.get_by_name(relation)
        
        query_vec = HDC_Math.bind(vec_s, vec_r)
        raw_result = HDC_Math.unbind(global_memory, query_vec)
        idx, obj_name = memory_bank.query(raw_result)
        
        truth = (subject, relation, obj_name)
        print(f"\033[92m[System Log] Absolute Truth Retrieved: {truth}\033[0m")
        
        print("[Translator 👄] Generating natural response...")
        final_answer = generate_answer_with_llm(user_input, truth, model)
        
        print(f"\nNSA 🤖: \033[96m{final_answer}\033[0m")

if __name__ == "__main__":
    chat_loop()
