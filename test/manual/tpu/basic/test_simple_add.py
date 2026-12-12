# python3 test_simple_add.py

import torch
import os
import torch_tpu
TPU = "tpu"

rank = int(os.environ.get("RANK"))

torch_tpu.tpu.set_device(rank)
device = torch.device(f"{TPU}:{rank}")

# init tensor
tensor_len = 4
a = torch.ones(tensor_len).float()
b = torch.ones(tensor_len).float()

a = a.to(device)
b = b.to(device)

c = a + b

# print results
results = c.cpu()
print("rank: {}, results: {}".format(rank, results))

