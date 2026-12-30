import torch
import time

device = "xpu"

a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

# Warmup
for _ in range(10):
    c = torch.matmul(a, b)

torch.xpu.synchronize()

start = time.perf_counter()

for _ in range(100):
    c = torch.matmul(a, b)

torch.xpu.synchronize()

elapsed = time.perf_counter() - start

print("GPU:", torch.xpu.get_device_name(0))
print("Average time:", elapsed / 100 * 1000, "ms")
print("Device:", c.device)
