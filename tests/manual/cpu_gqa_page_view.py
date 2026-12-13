"""RSI candidate: avoid copying a single KV page for short contexts."""
from nanoxpu.atoms import Bound
from nanoxpu.vendor.cpu import CPUAttentionOps


class PageViewGQA(CPUAttentionOps):
    @staticmethod
    def _read(cache, blocks, length):
        if length <= cache.size(1):
            return cache[int(blocks[0]), :length]
        return CPUAttentionOps._read(cache, blocks, length)


def build(deps):
    return Bound(PageViewGQA())
