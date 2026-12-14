from collections import deque
import xxhash
import numpy as np

from nanoxpu.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def invalidate_idle_prefixes(self):
        if self.used_block_ids or any(block.ref_count for block in self.blocks):
            raise RuntimeError("cannot invalidate active block contents")
        self.hash_to_block_id.clear()
        for block in self.blocks:
            block.update(-1, [])

    def _prefix(self, seq, evicted=()):
        h = -1
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or block_id in evicted or self.blocks[block_id].token_ids != token_ids:
                break
            yield block_id

    def can_allocate(self, seq: Sequence) -> int:
        prefix = list(self._prefix(seq))
        needed = seq.num_blocks - sum(i in self.used_block_ids for i in prefix)
        return len(prefix) if needed <= len(self.free_block_ids) else -1

    def preview_admissions(self, waiting):
        """Mirror free-list order and prefix eviction without reserving real pages."""
        pinned, evicted = set(), set()
        free = (page for page in self.free_block_ids if page not in pinned)
        for seq in waiting:
            if seq.block_table:
                yield seq, None
                continue
            prefix = list(self._prefix(seq, evicted))
            for page in prefix:
                if page not in self.used_block_ids and page not in pinned:
                    pinned.add(page)
            needed = seq.num_blocks - len(prefix)
            if needed + len(pinned) + len(evicted) > len(self.free_block_ids):
                return
            evicted.update(next(free) for _ in range(needed))
            yield seq, len(prefix)

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def reserve_private(self, seq: Sequence, capacity_tokens: int):
        """Reserve a whole P/D attempt without borrowing or publishing prefix-cache blocks."""
        if seq.block_table or capacity_tokens < len(seq):
            raise ValueError("private reservation requires an empty block table and sufficient capacity")
        count = (capacity_tokens + self.block_size - 1) // self.block_size
        if count > len(self.free_block_ids):
            raise ValueError("insufficient private KV block capacity")
        seq.private_kv = True
        seq.block_table = [self._allocate_block() for _ in range(count)]

    def retain(self, block_ids):
        if len(set(block_ids)) != len(block_ids) or any(block not in self.used_block_ids for block in block_ids):
            raise ValueError("cannot retain blocks outside an owned allocation")
        for block_id in block_ids:
            self.blocks[block_id].ref_count += 1

    def release(self, block_ids):
        if len(set(block_ids)) != len(block_ids) or any(block not in self.used_block_ids for block in block_ids):
            raise ValueError("cannot release unowned blocks")
        for block_id in reversed(block_ids):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= max(0, seq.num_blocks - len(seq.block_table))

    def may_append(self, seq: Sequence):
        while len(seq.block_table) < seq.num_blocks:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        if seq.private_kv:
            return
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
