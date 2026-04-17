import os
import json
import re
import requests
from bs4 import BeautifulSoup
import ollama

def fetch_wikipedia_text(title="Steve_Jobs"):
    print(f"--- 1. Fetching Wikipedia page for '{title}' ---")
    url = f"https://en.wikipedia.org/wiki/{title}"
    try:
        headers = {'User-Agent': 'NSA_Bot/1.0 (test@example.com)'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except Exception as e:
        print(f"[Error] Failed to fetch {url}: {e}")
        return ""
        
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Extract text from paragraphs
    paragraphs = soup.find_all('p')
    
    # We only take the first few meaningful paragraphs to avoid overloading the small LLM
    content = ""
    for p in paragraphs:
        text = p.get_text().strip()
        if len(text) > 50: # Filter out empty or very short lines
            content += text + " "
            if len(content) > 1500: # Limit length for quick testing
                break
                
    # Basic cleanup (remove citations like [1], [2])
    content = re.sub(r'\[\d+\]', '', content)
    print(f"Successfully fetched {len(content)} characters of text.")
    return content

def extract_triplets_with_llm(text, model_name="qwen2.5:7b"):
    print(f"\n--- 2. Connecting to local Ollama ({model_name}) ---")
    print("Sending text to LLM for Information Extraction (This might take a moment depending on your GPU)...")
    
    system_prompt = """
    You are an expert Knowledge Graph Information Extractor.
    Your task is to extract relationships from the given text and output them as a strict JSON list of triplets.
    Format: [["Subject", "Relation", "Object"], ["Subject", "Relation", "Object"]]
    
    Rules:
    1. Only output valid JSON. No explanations, no markdown blocks.
    2. Keep entities concise (e.g., "Steve Jobs", not "Steven Paul Jobs the founder").
    3. Keep relations concise and lower_snake_case (e.g., "founder_of", "born_in").
    4. Extract at most 10 most important facts.
    """
    
    try:
        response = ollama.chat(model=model_name, messages=[
            {
                'role': 'system',
                'content': system_prompt
            },
            {
                'role': 'user',
                'content': f"Text to extract from:\n{text}"
            }
        ])
        
        raw_output = response['message']['content']
        
        # Try to parse JSON. Sometimes LLMs wrap in ```json ... ```
        json_str = raw_output
        match = re.search(r'\[\s*\[.*\]\s*\]', raw_output, re.DOTALL)
        if match:
            json_str = match.group(0)
            
        triplets = json.loads(json_str)
        return triplets
        
    except ollama.ResponseError as e:
        print(f"\n[Error] Ollama Error: {e}")
        if "not found" in str(e).lower():
            print(f"Please run `ollama run {model_name}` in another terminal to download the model.")
        return []
    except json.JSONDecodeError:
        print("\n[Error] LLM did not return valid JSON. Raw output was:")
        print(raw_output)
        return []
    except Exception as e:
        print(f"\n[Error] Connection failed: {e}")
        print("Please ensure Ollama is installed and running (https://ollama.com/).")
        return []

def main():
    # 1. Fetch
    title = "Steve_Jobs"
    text = fetch_wikipedia_text(title)
    if not text:
        return
        
    print("\nPreview of extracted text:")
    print(text[:300] + "...\n")
    
    # 2. Extract
    model = "qwen2.5:7b"
    triplets = extract_triplets_with_llm(text, model_name=model)
    
    if triplets:
        print(f"\n--- 3. Extraction Successful: Found {len(triplets)} triplets ---")
        for t in triplets:
            print(f" - {t[0]} --[{t[1]}]--> {t[2]}")
            
        # 3. Save to disk
        out_dir = os.path.join(os.path.dirname(__file__), 'synthetic')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, 'web_extracted_facts.json')
        
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(triplets, f, indent=2, ensure_ascii=False)
            
        print(f"\nSaved structured triplets to {out_path}")
        print("Phase 9.1 complete. Data is ready for NSA Knowledge Absorption.")
    else:
        print("\nExtraction failed. Please check the errors above.")

if __name__ == "__main__":
    main()
