# torchrun --nproc_per_node 2 --nnodes 1 test_all_reduce.py
# python3 -m torch.distributed.run --nproc_per_node 2 --nnodes 1 test_all_reduce.py

import torch
import torch.distributed as dist
import os
import torch_tpu
TPU = "tpu"

# get rank and world_size from env
rank = int(os.environ.get("RANK"))
world_size = int(os.environ.get("WORLD_SIZE"))

pg_options = torch_tpu.ProcessGroupSCCLOptions()

# these are legecy, CHIP_MAP is not used anymore
# there are three forms of rank_table mamual setting:
#  1.read_rank_table
#  2.CHIP_MAP env
#  3. chip_map variable
# torch_tpu.tpu.set_chip_map(options, use_rank_table=False)
# init device
# torch_tpu.tpu.set_device(options.chip_map[rank])
# device = torch.device(f"{TPU}:{options.chip_map[rank]}")

torch_tpu.tpu.set_device(rank)
device = torch.device(f"{TPU}:{rank}")

# init backend
dist.init_process_group(
    backend="sccl",
    rank=rank,
    world_size=world_size,
    pg_options=pg_options)
    
# init tensor
tensor_len = 4
tensor = torch.ones(tensor_len).float()
print("rank: {}, {}".format(rank, tensor))

# converting a CPU Tensor with pinned memory to a TPU Tensor
if torch_tpu.tpu.current_device() == device.index:
  tensor = tensor.to(device)

# all_reduce
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

# print results
results = tensor.cpu()
print("rank: {}, results: {}".format(rank, results))

