import networkx as nx
import random
import json
import os

class SyntheticFamilyGraph:
    def __init__(self, num_families=10, generations=5):
        self.num_families = num_families
        self.generations = generations
        self.G = nx.DiGraph()
        self.nodes_count = 0
        
    def _create_node(self):
        node_id = f"P{self.nodes_count}"
        self.nodes_count += 1
        return node_id
        
    def generate_graph(self):
        """Generates a multi-generational family tree graph."""
        for f in range(self.num_families):
            current_gen = [self._create_node() for _ in range(random.randint(1, 3))]
            self.G.add_nodes_from(current_gen)
            
            for gen in range(self.generations - 1):
                next_gen = []
                # Each person in current gen has a chance to have children
                for parent in current_gen:
                    num_children = random.randint(0, 3)
                    if num_children == 0 and len(current_gen) == 1:
                        num_children = 1 # Ensure chain doesn't break too early if possible
                        
                    for _ in range(num_children):
                        child = self._create_node()
                        self.G.add_edge(parent, child, relation="parent_of")
                        self.G.add_edge(child, parent, relation="child_of")
                        next_gen.append(child)
                        
                # Add marriages (spouses) - simplified
                if len(current_gen) > 1:
                    # Randomly marry some people in the same generation within the same family (for simplicity in graph)
                    # Or better, just sibling relationships
                    for i in range(len(current_gen)-1):
                        for j in range(i+1, len(current_gen)):
                            # If they share the same parents, they are siblings
                            p_i = list(self.G.successors(current_gen[i])) # Actually we need predecessors for parents
                            pred_i = set([p for p in self.G.predecessors(current_gen[i]) if self.G.edges[p, current_gen[i]]['relation'] == 'parent_of'])
                            pred_j = set([p for p in self.G.predecessors(current_gen[j]) if self.G.edges[p, current_gen[j]]['relation'] == 'parent_of'])
                            
                            if pred_i and pred_i.intersection(pred_j):
                                self.G.add_edge(current_gen[i], current_gen[j], relation="sibling_of")
                                self.G.add_edge(current_gen[j], current_gen[i], relation="sibling_of")
                
                if not next_gen:
                    break
                current_gen = next_gen
                
    def extract_triplets(self):
        """Extracts all explicit 1-hop relationships."""
        triplets = []
        for u, v, data in self.G.edges(data=True):
            triplets.append((u, data['relation'], v))
        return triplets

    def generate_n_hop_queries(self, n=3, num_queries=100):
        """
        Generates n-hop queries that are NOT explicitly in the 1-hop set.
        For example, A -> parent_of -> B -> parent_of -> C -> parent_of -> D (3-hop).
        Target relation: great_parent_of
        """
        queries = []
        nodes = list(self.G.nodes())
        
        # We find paths of exactly length n
        valid_paths = []
        for src in nodes:
            # We only look at 'parent_of' chains to build great-grandparent logic
            # This makes the logic strict and deterministic
            queue = [(src, [src])]
            while queue:
                curr, path = queue.pop(0)
                if len(path) == n + 1:
                    valid_paths.append(path)
                    continue
                
                for neighbor in self.G.successors(curr):
                    if self.G.edges[curr, neighbor]['relation'] == "parent_of":
                        queue.append((neighbor, path + [neighbor]))
                        
        random.shuffle(valid_paths)
        
        for path in valid_paths[:num_queries]:
            src = path[0]
            dst = path[-1]
            # Construct context: The 1-hop links
            context = []
            for i in range(len(path)-1):
                context.append((path[i], "parent_of", path[i+1]))
            
            # The query is to infer the relationship between src and dst.
            # E.g. A is great-grandparent of D
            target_relation = f"{n}_hop_parent"
            queries.append({
                "context": context,
                "query": (src, "?", dst),
                "answer": target_relation
            })
            
        return queries

def main():
    generator = SyntheticFamilyGraph(num_families=5, generations=6)
    generator.generate_graph()
    
    # 1. Base facts (Train Data)
    train_triplets = generator.extract_triplets()
    
    # 2. 3-hop reasoning queries (Test Data for zero-shot logical generalization)
    test_queries_3hop = generator.generate_n_hop_queries(n=3, num_queries=20)
    # 3. 4-hop reasoning queries
    test_queries_4hop = generator.generate_n_hop_queries(n=4, num_queries=10)

    print(f"--- Graph Statistics ---")
    print(f"Total Nodes (Entities): {generator.G.number_of_nodes()}")
    print(f"Total Edges (1-hop relations): {generator.G.number_of_edges()}")
    
    print(f"\n--- Sample Training Facts (1-hop) ---")
    for t in train_triplets[:5]:
        print(f"{t[0]} -> {t[1]} -> {t[2]}")
        
    print(f"\n--- Sample Test Logic (3-hop) ---")
    if test_queries_3hop:
        q = test_queries_3hop[0]
        print(f"Context (Given to model):")
        for c in q["context"]:
            print(f"  {c[0]} -> {c[1]} -> {c[2]}")
        print(f"Query: {q['query'][0]} -> {q['query'][1]} -> {q['query'][2]}")
        print(f"Expected Answer: {q['answer']}")
    else:
        print("No 3-hop paths found, try increasing generations.")

    # Save to disk
    os.makedirs('data/synthetic', exist_ok=True)
    with open('data/synthetic/train_facts.json', 'w') as f:
        json.dump(train_triplets, f, indent=2)
    with open('data/synthetic/test_3hop.json', 'w') as f:
        json.dump(test_queries_3hop, f, indent=2)
    with open('data/synthetic/test_4hop.json', 'w') as f:
        json.dump(test_queries_4hop, f, indent=2)
    print(f"\nSaved datasets to data/synthetic/")

if __name__ == "__main__":
    main()
