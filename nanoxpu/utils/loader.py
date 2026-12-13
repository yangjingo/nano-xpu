import os
from collections import defaultdict
from glob import glob

import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str, *, strict=False):
    packed = getattr(model, "packed_modules_mapping", {})
    expected_shards = defaultdict(set)
    for target, shard in packed.values():
        expected_shards[target].add(shard)
    seen = defaultdict(set)
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as weights:
            for name in weights.keys():
                prefix, _, leaf = name.rpartition(".")
                parent, _, module = prefix.rpartition(".")
                if module in packed:
                    target, shard = packed[module]
                    param = model.get_parameter(".".join((parent, target, leaf)))
                    param.weight_loader(param, weights.get_tensor(name), shard)
                    seen[id(param)].add(shard)
                else:
                    param = model.get_parameter(name)
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, weights.get_tensor(name))
                    seen[id(param)].add(None)
    if strict:
        for name, param in model.named_parameters():
            module = name.rpartition(".")[0].rpartition(".")[2]
            expected = expected_shards.get(module, {None})
            if seen[id(param)] != expected:
                raise ValueError(f"missing or incomplete checkpoint parameter: {name}")
