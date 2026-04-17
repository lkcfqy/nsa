import os
import sys
import json
import time
import random
import re
import requests
from bs4 import BeautifulSoup
import torch
import ollama

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.hdc_resonator import HDC_Math, ItemMemory
import warnings
warnings.simplefilter("ignore")

BRAIN_PATH = os.path.join(os.path.dirname(__file__), 'synthetic/nsa_brain.pt')

def load_brain():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if os.path.exists(BRAIN_PATH):
        state = torch.load(BRAIN_PATH, map_location=device, weights_only=False)
        global_memory = state['global_graph_memory']
        vocab_list = state['vocab_list']
        item_mem_tensor = state['item_memory_tensor']
        
        memory_bank = ItemMemory(vocab_list, dim=global_memory.shape[0], device=device)
        memory_bank.memory = item_mem_tensor
        return global_memory, memory_bank, vocab_list, device
    else:
        print("[System] No existing brain found. Starting fresh...")
        return None, None, [], device

def save_brain(global_memory, memory_bank, vocab_list):
    state = {
        'global_graph_memory': global_memory,
        'vocab_list': vocab_list,
        'item_memory_tensor': memory_bank.memory
    }
    torch.save(state, BRAIN_PATH)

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
                if len(content) > 1500: # read first ~1500 chars to save LLM time
                    break
        content = re.sub(r'\[\d+\]', '', content)
        
        # Extract links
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
    
    global_memory, memory_bank, vocab_list, device = load_brain()
    
    # If no brain, init
    if global_memory is None:
        HDC_DIM = 1000000
        global_memory = torch.zeros(HDC_DIM, dtype=torch.int32, device=device)
        vocab_list = ["_init_"]
        memory_bank = ItemMemory(vocab_list, dim=HDC_DIM, device=device)
    
    print("===========================================")
    print(" 🌐 NSA Autonomous Web Learner Started 🌐 ")
    print("===========================================")
    print("[🛡️ Safety] Auto-Save Enabled: Memory will be flushed to disk after EVERY page.")
    
    try:
        while queue:
            topic = queue.pop(0)
            if topic in visited:
                continue
                
            visited.add(topic)
            print(f"\n[📚 Surfing] Currently reading: {topic.replace('_', ' ')}")
            
            text, new_links = fetch_wiki_page(topic)
            if not text:
                continue
                
            # Add some new links to queue to keep surfing
            queue.extend(random.sample(new_links, min(5, len(new_links))))
            
            print(f"[🧠 Thinking] Extracting knowledge with LLM...")
            triplets = extract_triplets(text)
            
            if not triplets:
                print("[!] No clear facts found or LLM parse failed. Moving on.")
                continue
                
            print(f"[+] Found {len(triplets)} facts.")
            
            # Identify new vocabulary
            new_words = set()
            bound_facts = []
            
            for t in triplets:
                if len(t) != 3: continue
                s, r, o = [str(x).lower().replace(" ", "_") for x in t]
                for word in (s, r, o):
                    if word not in vocab_list:
                        new_words.add(word)
                        
            # Update Brain with new concepts
            if new_words:
                new_words_list = list(new_words)
                memory_bank.add_concepts(new_words_list)
                # vocab_list is referenced inside memory_bank and gets updated automatically
                print(f"[+] Brain expanded: Learned {len(new_words)} new concepts.")
                
            # Fold knowledge into HDC
            for t in triplets:
                if len(t) != 3: continue
                s, r, o = [str(x).lower().replace(" ", "_") for x in t]
                vec_s = memory_bank.get_by_name(s)
                vec_r = memory_bank.get_by_name(r)
                vec_o = memory_bank.get_by_name(o)
                fact_vec = HDC_Math.bind(HDC_Math.bind(vec_s, vec_r), vec_o)
                bound_facts.append(fact_vec)
                print(f"  -> Folded: {s} + {r} + {o}")
                
            if bound_facts:
                global_memory = HDC_Math.bundle([global_memory] + bound_facts)
                
            # CRITICAL: Save brain immediately
            save_brain(global_memory, memory_bank, vocab_list)
            print("[💾 Saved] Brain state securely written to disk. Safe to close terminal.")
            
            # Rest to avoid ban
            sleep_time = random.uniform(2.0, 4.0)
            print(f"[zzZ] Resting for {sleep_time:.1f}s...")
            time.sleep(sleep_time)
            
    except KeyboardInterrupt:
        print("\n[Stop] Surfing interrupted by user. Brain was safely saved during the last loop.")

if __name__ == "__main__":
    start_topic = "Artificial_intelligence"
    run_surfing_daemon(start_topic)
