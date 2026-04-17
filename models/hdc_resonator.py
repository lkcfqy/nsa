import torch

class HDC_Math:
    @staticmethod
    def bind(x, y):
        return x * y
        
    @staticmethod
    def unbind(x, y):
        # For bipolar, unbinding is the same as binding
        return x * y

    @staticmethod
    def bundle(vectors):
        if isinstance(vectors, list):
            stacked = torch.stack(vectors, dim=0)
        else:
            stacked = vectors
        summed = torch.sum(stacked, dim=0)
        res = torch.sign(summed)
        res[res == 0] = 1 
        return res.to(torch.int8)

class ItemMemory:
    def __init__(self, names, dim=10000, device='cpu'):
        self.names = names
        self.num_items = len(names)
        self.dim = dim
        self.memory = torch.sign(torch.randn(self.num_items, dim, device=device)).to(torch.int8)
        self.memory[self.memory == 0] = 1
        
    def get(self, idx):
        return self.memory[idx]
        
    def get_by_name(self, name):
        idx = self.names.index(name)
        return self.memory[idx]
        
    def query(self, search_vector):
        similarities = torch.matmul(self.memory.float(), search_vector.float()) / self.dim
        idx = torch.argmax(similarities).item()
        return idx, self.names[idx]
        
    def query_with_score(self, search_vector):
        similarities = torch.matmul(self.memory.float(), search_vector.float()) / self.dim
        idx = torch.argmax(similarities).item()
        return idx, self.names[idx], similarities[idx].item()

    def add_concepts(self, new_names):
        if not new_names:
            return
        self.names.extend(new_names)
        self.num_items = len(self.names)
        new_memory = torch.sign(torch.randn(len(new_names), self.dim, device=self.memory.device)).to(torch.int8)
        new_memory[new_memory == 0] = 1
        self.memory = torch.cat([self.memory, new_memory], dim=0)

class ResonatorNetwork:
    def __init__(self, memories, max_iters=10):
        # memories: list of ItemMemory
        self.memories = memories
        self.max_iters = max_iters
        
    def infer(self, combined_vector):
        """
        Extracts factors X, Y... from combined_vector = bind(X, Y...)
        """
        num_factors = len(self.memories)
        
        # Init with superposition
        estimates = [HDC_Math.bundle(mem.memory) for mem in self.memories]
            
        for step in range(self.max_iters):
            next_estimates = []
            for i in range(num_factors):
                search = combined_vector.clone()
                for j in range(num_factors):
                    if i != j:
                        search = HDC_Math.unbind(search, estimates[j])
                
                idx, _ = self.memories[i].query(search)
                next_estimates.append(self.memories[i].get(idx))
                
            # Convergence check
            converged = True
            for i in range(num_factors):
                if not torch.equal(estimates[i], next_estimates[i]):
                    converged = False
                    break
                    
            estimates = next_estimates
            if converged:
                return estimates, step + 1
                
        return estimates, self.max_iters

if __name__ == "__main__":
    print("--- Testing HDC Resonator ---")
    D = 10000
    mems1 = ItemMemory(['A', 'B', 'C'], dim=D)
    mems2 = ItemMemory(['X', 'Y', 'Z'], dim=D)
    
    # Target: A * Y
    vec_A = mems1.get_by_name('A')
    vec_Y = mems2.get_by_name('Y')
    
    S = HDC_Math.bind(vec_A, vec_Y)
    
    # Add some noise (simulate imperfect VQ bridge)
    noise_mask = torch.rand(D) > 0.8
    S_noisy = S.clone()
    S_noisy[noise_mask] = S_noisy[noise_mask] * -1
    
    resonator = ResonatorNetwork([mems1, mems2])
    results, steps = resonator.infer(S_noisy)
    
    idx1, name1 = mems1.query(results[0])
    idx2, name2 = mems2.query(results[1])
    
    print(f"Decoded Factors: {name1}, {name2} in {steps} steps.")
    assert name1 == 'A' and name2 == 'Y', "Resonator Failed!"
    print("Test Passed: HDC Resonator securely unbound noisy vectors within max iterations.")
