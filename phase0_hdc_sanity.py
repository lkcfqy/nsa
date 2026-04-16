import torch
import time
import sys

def benchmark_hdc_boolean(dim=10000, num_samples=1000):
    print(f"=== HDC Sanity Check (Boolean) ===")
    print(f"Dimension: {dim}, Samples: {num_samples}")
    
    # Check GPU availability (optional but good for future phases)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Device: {device}")

    # Generate random boolean tensors
    A = torch.randint(0, 2, (num_samples, dim), dtype=torch.bool, device=device)
    B = torch.randint(0, 2, (num_samples, dim), dtype=torch.bool, device=device)

    print(f"\n--- Accuracy Verification ---")
    # Binding: Bitwise XOR
    # A ^ B
    C = torch.bitwise_xor(A, B)
    
    # Unbinding: C ^ B should equal A
    A_reconstructed = torch.bitwise_xor(C, B)
    
    # Verify Exact Match
    exact_match = torch.equal(A, A_reconstructed)
    accuracy = (A == A_reconstructed).float().mean().item() * 100
    print(f"Binding/Unbinding Exact Match: {exact_match}")
    print(f"Binding/Unbinding Accuracy: {accuracy:.2f}%")

    # Bundling: Majority Vote (requires mapping to ints for sum)
    # Let's test bundling 3 vectors together
    V1 = torch.randint(0, 2, (num_samples, dim), dtype=torch.bool, device=device)
    V2 = torch.randint(0, 2, (num_samples, dim), dtype=torch.bool, device=device)
    V3 = torch.randint(0, 2, (num_samples, dim), dtype=torch.bool, device=device)
    
    # Convert to int8: 1 for True, -1 for False
    V1_int = torch.where(V1, torch.tensor(1, dtype=torch.int8, device=device), torch.tensor(-1, dtype=torch.int8, device=device))
    V2_int = torch.where(V2, torch.tensor(1, dtype=torch.int8, device=device), torch.tensor(-1, dtype=torch.int8, device=device))
    V3_int = torch.where(V3, torch.tensor(1, dtype=torch.int8, device=device), torch.tensor(-1, dtype=torch.int8, device=device))
    
    bundle_sum = V1_int + V2_int + V3_int
    bundled = bundle_sum > 0 # Majority vote (ties are impossible with odd number of vectors)
    print(f"Bundling (Majority Vote of 3 vectors) completed successfully.")

    print(f"\n--- Performance & Memory Benchmark ---")
    # Memory profiling
    A_size_kb = A.element_size() * A.nelement() / 1024
    print(f"Memory footprint for {num_samples} vectors of dim {dim}: {A_size_kb:.2f} KB")
    
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    
    # Time profiling: Binding
    start_time = time.time()
    for _ in range(100):
        _ = torch.bitwise_xor(A, B)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
        
    end_time = time.time()
    avg_bind_time_ms = ((end_time - start_time) / 100) * 1000
    print(f"Average Bind (XOR) Time ({num_samples} samples): {avg_bind_time_ms:.4f} ms")

    # Print VRAM if CUDA
    if device.type == 'cuda':
        peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"Peak VRAM Usage: {peak_vram:.2f} MB")
        
    print(f"==================================\n")


def benchmark_hdc_int8(dim=10000, num_samples=1000):
    print(f"=== HDC Sanity Check (Int8/Bipolar) ===")
    print(f"Dimension: {dim}, Samples: {num_samples}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')

    # Bipolar representation: -1 and 1
    # Random uniform distribution, thresholded to {-1, 1}
    A = torch.sign(torch.randn((num_samples, dim), device=device)).to(torch.int8)
    # Handle zeros from sign function just in case
    A[A == 0] = 1 
    
    B = torch.sign(torch.randn((num_samples, dim), device=device)).to(torch.int8)
    B[B == 0] = 1

    print(f"\n--- Accuracy Verification ---")
    # Binding: Element-wise multiplication for bipolar
    C = A * B
    
    # Unbinding: For bipolar, self-inverse means C * B = A
    A_reconstructed = C * B
    
    exact_match = torch.equal(A, A_reconstructed)
    accuracy = (A == A_reconstructed).float().mean().item() * 100
    print(f"Binding/Unbinding Exact Match: {exact_match}")
    print(f"Binding/Unbinding Accuracy: {accuracy:.2f}%")

    print(f"\n--- Performance & Memory Benchmark ---")
    A_size_kb = A.element_size() * A.nelement() / 1024
    print(f"Memory footprint for {num_samples} vectors of dim {dim}: {A_size_kb:.2f} KB (8x larger than optimal bitpacking, but still tiny)")

    start_time = time.time()
    for _ in range(100):
        _ = A * B
        
    if device.type == 'cuda':
        torch.cuda.synchronize()
        
    end_time = time.time()
    avg_bind_time_ms = ((end_time - start_time) / 100) * 1000
    print(f"Average Bind (Multiply) Time ({num_samples} samples): {avg_bind_time_ms:.4f} ms")
    print(f"==================================\n")

if __name__ == "__main__":
    benchmark_hdc_boolean()
    benchmark_hdc_int8()
