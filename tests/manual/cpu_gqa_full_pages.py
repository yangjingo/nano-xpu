"""RSI candidate: use a contiguous view when an attention row spans adjacent pages."""
from nanoxpu.atoms import Bound
from nanoxpu.vendor.cpu import CPUAttentionOps


class AdjacentPageGQA(CPUAttentionOps):
    @staticmethod
    def _read(cache, blocks, length):
        count = (length + cache.size(1) - 1) // cache.size(1)
        pages = blocks[:count].tolist()
        first = pages[0]
        if pages == list(range(first, first + count)):
            return cache[first:first + count].flatten(0, 1)[:length]
        return CPUAttentionOps._read(cache, blocks, length)


def build(deps):
    return Bound(AdjacentPageGQA())
