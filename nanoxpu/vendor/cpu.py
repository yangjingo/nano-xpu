"""Synchronous single-rank CPU operators over Nano-XPU's paged KV layout."""
import torch
import torch.nn.functional as F


class CPUDeviceOps:
    def empty(self, *shape, **kwargs):
        return torch.empty(*shape, device="cpu", **kwargs)

    def upload(self, value, dtype):
        return torch.tensor(value, dtype=dtype, device="cpu")

    def synchronize(self):
        # The host call returns after these CPU tensor operations have finished.
        pass

    empty_cache = reset_peak = synchronize


class LocalCollective:
    def rank(self):
        return 0

    def size(self):
        return 1

    def barrier(self):
        pass

    def all_reduce(self, tensor):
        pass

    def gather(self, tensor, outputs, dst):
        if dst != 0 or outputs is None or len(outputs) != 1:
            raise ValueError("local gather requires one rank-zero destination")
        outputs[0].copy_(tensor)


class CPUAttentionOps:
    def store(self, k, v, k_cache, v_cache, slots):
        k_cache.flatten(0, 1).index_copy_(0, slots.long(), k.contiguous())
        v_cache.flatten(0, 1).index_copy_(0, slots.long(), v.contiguous())

    @staticmethod
    def _read(cache, blocks, length):
        count = (length + cache.size(1) - 1) // cache.size(1)
        return cache.index_select(0, blocks[:count]).flatten(0, 1)[:length]

    @staticmethod
    def _attend(q, k, v, scale):
        # Chunked prefill and decode queries correspond to the tail of the keys.
        keys = torch.arange(k.size(0), device=q.device)
        mask = keys <= keys[-q.size(0):, None]
        groups = q.size(1) // k.size(1)
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        return F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
            attn_mask=mask, scale=scale,
        ).transpose(0, 1)

    def prefill(self, q, k, v, *, context, scale):
        query_offsets = context.cu_seqlens_q.tolist()
        key_offsets = context.cu_seqlens_k.tolist()
        output = []
        for row, (start, end) in enumerate(zip(query_offsets, query_offsets[1:])):
            lo, hi = key_offsets[row:row + 2]
            if context.block_tables is None:
                keys, values = k[lo:hi], v[lo:hi]
            else:
                blocks = context.block_tables[row]
                keys, values = self._read(k, blocks, hi - lo), self._read(v, blocks, hi - lo)
            output.append(self._attend(q[start:end], keys, values, scale))
        return torch.cat(output)

    def decode(self, q, k_cache, v_cache, *, context, scale):
        output = []
        for query, blocks, length in zip(q, context.block_tables, context.context_lens.tolist()):
            keys, values = self._read(k_cache, blocks, length), self._read(v_cache, blocks, length)
            output.append(self._attend(query.unsqueeze(0), keys, values, scale))
        return torch.cat(output)
