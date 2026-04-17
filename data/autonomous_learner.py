import os
import sys
import json
import time
import random
import re
import glob
import requests
from bs4 import BeautifulSoup
import torch
import ollama

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hdc_resonator import HDC_Math, ItemMemory
import warnings
warnings.simplefilter("ignore")

DATA_DIR = os.path.join(os.path.dirname(__file__), 'synthetic')
DICT_PATH = os.path.join(DATA_DIR, 'nsa_dict.pt')
MAX_FACTS_PER_CHUNK = 10000
HDC_DIM = 100000

def get_latest_chunk_idx():
    chunks = glob.glob(os.path.join(DATA_DIR, 'nsa_brain_chunk_*.pt'))
    if not chunks:
        return 0
    indices = []
    for c in chunks:
        match = re.search(r'chunk_(\d+)\.pt', c)
        if match:
            indices.append(int(match.group(1)))
    return max(indices) if indices else 0

def load_brain():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Dict
    if os.path.exists(DICT_PATH):
        state = torch.load(DICT_PATH, map_location=device, weights_only=False)
        vocab_list = state['vocab_list']
        item_mem_tensor = state['item_memory_tensor']
        memory_bank = ItemMemory(vocab_list, dim=HDC_DIM, device=device)
        memory_bank.memory = item_mem_tensor
    else:
        print("[System] No dict found. Starting fresh...")
        vocab_list = ["_init_"]
        memory_bank = ItemMemory(vocab_list, dim=HDC_DIM, device=device)
        
    # Load Latest Chunk
    chunk_idx = get_latest_chunk_idx()
    chunk_path = os.path.join(DATA_DIR, f'nsa_brain_chunk_{chunk_idx}.pt')
    
    if os.path.exists(chunk_path):
        state = torch.load(chunk_path, map_location=device, weights_only=False)
        global_memory = state['global_graph_memory']
        fact_count = state.get('fact_count', 0)
    else:
        global_memory = torch.zeros(HDC_DIM, dtype=torch.int32, device=device)
        fact_count = 0
        
    return global_memory, memory_bank, vocab_list, chunk_idx, fact_count, device

def save_brain(global_memory, memory_bank, vocab_list, chunk_idx, fact_count):
    # Save Dict
    torch.save({
        'vocab_list': vocab_list,
        'item_memory_tensor': memory_bank.memory
    }, DICT_PATH)
    
    # Save Chunk
    chunk_path = os.path.join(DATA_DIR, f'nsa_brain_chunk_{chunk_idx}.pt')
    torch.save({
        'global_graph_memory': global_memory,
        'fact_count': fact_count
    }, chunk_path)

def fetch_wiki_page(title):
    url = f"https://en.wikipedia.org/wiki/{title}"
    try:
        headers = {'User-Agent': 'NSA_Autonomous_Agent/1.0 (test@example.com)'}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return "", []
            
        soup = BeautifulSoup(response.content, 'html.parser')
        paragraphs = soup.find_all('p')
        content = ""
        for p in paragraphs:
            text = p.get_text().strip()
            if len(text) > 50:
                content += text + " "
                if len(content) > 1500:
                    break
        content = re.sub(r'\[\d+\]', '', content)
        
        links = []
        for a in soup.find_all('a', href=True):
            href = a.get('href', '')
            if href.startswith('/wiki/') and ':' not in href:
                link_title = href.split('/wiki/')[1]
                links.append(link_title)
                
        return content, list(set(links))
    except Exception as e:
        print(f"[Error] Fetch failed for {title}: {e}")
        return "", []

def extract_triplets(text, model_name="qwen2.5:7b"):
    prompt = """
    Extract relations from the text as a strict JSON list of triplets: [["Subject", "Relation", "Object"], ...].
    Use lower_snake_case. Keep it extremely concise. Extract max 5 most important facts.
    Only output JSON.
    """
    try:
        res = ollama.chat(model=model_name, messages=[
            {'role': 'system', 'content': prompt},
            {'role': 'user', 'content': f"Text:\n{text}"}
        ])
        raw = res['message']['content']
        match = re.search(r'\[\s*\[.*\]\s*\]', raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return []
    except Exception:
        return []

def run_surfing_daemon(start_topic):
    queue = [start_topic]
    visited = set()
    
    global_memory, memory_bank, vocab_list, chunk_idx, fact_count, device = load_brain()
    
    print("===========================================")
    print(" 🌐 NSA Autonomous Web Learner Started 🌐 ")
    print(f" Loaded Dict: {len(vocab_list)} concepts")
    print(f" Loaded Chunk {chunk_idx}: {fact_count} / {MAX_FACTS_PER_CHUNK} facts")
    print("===========================================")
    
    try:
        while queue:
            # Chunk Rollover Logic
            if fact_count >= MAX_FACTS_PER_CHUNK:
                print(f"[🛡️ Chunk Limit Reached] Chunk {chunk_idx} is full ({fact_count} facts). Rolling over to Chunk {chunk_idx + 1}...")
                chunk_idx += 1
                fact_count = 0
                global_memory = torch.zeros(HDC_DIM, dtype=torch.int32, device=device)
                save_brain(global_memory, memory_bank, vocab_list, chunk_idx, fact_count)
                
            topic = queue.pop(0)
            if topic in visited:
                continue
                
            visited.add(topic)
            print(f"\n[📚 Surfing] Currently reading: {topic.replace('_', ' ')}")
            
            text, new_links = fetch_wiki_page(topic)
            if not text:
                continue
                
            queue.extend(random.sample(new_links, min(5, len(new_links))))
            
            print(f"[🧠 Thinking] Extracting knowledge with LLM...")
            triplets = extract_triplets(text)
            
            if not triplets:
                continue
                
            new_words = set()
            bound_facts = []
            
            for t in triplets:
                if len(t) != 3: continue
                s, r, o = [str(x).lower().replace(" ", "_") for x in t]
                for word in (s, r, o):
                    if word not in vocab_list:
                        new_words.add(word)
                        
            if new_words:
                new_words_list = list(new_words)
                memory_bank.add_concepts(new_words_list)
                print(f"[+] Brain expanded: Learned {len(new_words)} new concepts.")
                
            valid_triplets_count = 0
            for t in triplets:
                if len(t) != 3: continue
                s, r, o = [str(x).lower().replace(" ", "_") for x in t]
                vec_s = memory_bank.get_by_name(s)
                vec_r = memory_bank.get_by_name(r)
                vec_o = memory_bank.get_by_name(o)
                fact_vec = HDC_Math.bind(HDC_Math.bind(vec_s, vec_r), vec_o)
                bound_facts.append(fact_vec)
                valid_triplets_count += 1
                
            if bound_facts:
                global_memory = HDC_Math.bundle([global_memory] + bound_facts)
                fact_count += valid_triplets_count
                
            save_brain(global_memory, memory_bank, vocab_list, chunk_idx, fact_count)
            print(f"[💾 Saved] Chunk {chunk_idx} Progress: {fact_count}/{MAX_FACTS_PER_CHUNK} facts. Safe to close.")
            
            sleep_time = random.uniform(2.0, 4.0)
            time.sleep(sleep_time)
            
    except KeyboardInterrupt:
        print("\n[Stop] Surfing interrupted. Brain was safely saved.")

if __name__ == "__main__":
    start_topic = "Artificial_intelligence"
    run_surfing_daemon(start_topic)
