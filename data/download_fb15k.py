import os
import urllib.request
import tarfile
import json

def fetch_fb15k_237():
    print("--- 启动 FB15K-237 真实世界知识图谱抓取程序 ---")
    data_dir = os.path.join(os.path.dirname(__file__), 'fb15k237')
    os.makedirs(data_dir, exist_ok=True)
    
    # 原始文本链接 (基于开源存放点)
    url = "https://raw.githubusercontent.com/thunlp/OpenKE/master/benchmarks/FB15K237/train2id.txt"
    ent_url = "https://raw.githubusercontent.com/thunlp/OpenKE/master/benchmarks/FB15K237/entity2id.txt"
    rel_url = "https://raw.githubusercontent.com/thunlp/OpenKE/master/benchmarks/FB15K237/relation2id.txt"
    
    print("正在拉取 Entity 实体集字典...")
    urllib.request.urlretrieve(ent_url, os.path.join(data_dir, "entity2id.txt"))
    print("正在拉取 Relation 关系集字典...")
    urllib.request.urlretrieve(rel_url, os.path.join(data_dir, "relation2id.txt"))
    print("正在拉取核心图谱训练边集...")
    urllib.request.urlretrieve(url, os.path.join(data_dir, "train2id.txt"))
    
    print("下载完毕。正在重新格式化清洗数据为 JSON...")
    
    # 将其转为 JSON 格式便于原有的 dataset 食用
    with open(os.path.join(data_dir, "train2id.txt"), 'r') as f:
        lines = f.readlines()
        
    num_triples = int(lines[0].strip())
    print(f"总计探测到 {num_triples} 条人类常识逻辑对。")
    
    # 我们抽取其中前 30,000 条作为第一轮实战 (避免显存撑爆)
    graph_edges = []
    for line in lines[1:30001]:
        # file format: h t r
        h, t, r = line.strip().split()
        graph_edges.append([f"E_{h}", f"R_{r}", f"E_{t}"])
        
    out_path = os.path.join(data_dir, "fb15k_30k_slice.json")
    with open(out_path, 'w') as f:
        json.dump(graph_edges, f, indent=2)
        
    print(f"\n清洗完成！文件已保存至： {out_path}")
    print("第一场真实战场试炼材料就绪。")

if __name__ == "__main__":
    fetch_fb15k_237()
