from types import SimpleNamespace

import pytest

from nanoxpu.kv.storage import PagedKVPool, kv_capacity


def config():
    hf = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, num_attention_heads=2,
                         hidden_size=4, dtype=SimpleNamespace(itemsize=2))
    return SimpleNamespace(hf_config=hf, kvcache_block_size=4, gpu_memory_utilization=0.8,
                           num_kvcache_blocks=-1)


def test_kv_capacity_and_views_are_owned_and_fenced():
    events = []
    cfg = config()
    layers = [SimpleNamespace(k_cache=None, v_cache=None) for _ in range(2)]
    model = SimpleNamespace(modules=lambda: layers)
    class Storage:
        def __getitem__(self, idx):
            return idx
    storage = Storage()
    cuda = SimpleNamespace(mem_get_info=lambda: (8000, 10000),
                           memory_stats=lambda: {"allocated_bytes.all.peak": 500, "allocated_bytes.all.current": 100},
                           synchronize=lambda: events.append("fence"))
    torch = SimpleNamespace(cuda=cuda, empty=lambda *shape: events.append(shape) or storage)
    pool = PagedKVPool(torch, cfg, model, 1)
    count, shape = kv_capacity(cfg, 8000, 10000, 500, 100, 1)
    assert count == 43 and shape == (2, 2, 43, 4, 2, 2)
    pool.start()
    assert cfg.num_kvcache_blocks == count and pool.cache is storage
    assert layers[1].k_cache == (0, 1) and layers[1].v_cache == (1, 1)
    pool.close()
    assert events == [shape, "fence"]
    assert all(layer.k_cache is None and layer.v_cache is None for layer in layers)
    assert pool.cache is None


def test_kv_rejects_model_layout_mismatch_before_allocation():
    cfg = config()
    cuda = SimpleNamespace(mem_get_info=lambda: (8000, 10000),
                           memory_stats=lambda: {"allocated_bytes.all.peak": 500, "allocated_bytes.all.current": 100})
    torch = SimpleNamespace(cuda=cuda, empty=lambda *shape: pytest.fail("unexpected allocation"))
    pool = PagedKVPool(torch, cfg, SimpleNamespace(modules=lambda: []), 1)
    with pytest.raises(ValueError, match="layout"):
        pool.start()
    assert cfg.num_kvcache_blocks == -1 and pool.cache is None


def test_rebuild_preserves_logical_capacity_and_original_empty_views():
    cfg = config()
    old_k, old_v = object(), object()
    layers = [SimpleNamespace(k_cache=old_k, v_cache=old_v) for _ in range(2)]
    class Storage:
        def __getitem__(self, idx): return idx
    device = SimpleNamespace(memory_info=lambda: (8000, 10000),
                             memory_stats=lambda: {"allocated_bytes.all.peak": 500, "allocated_bytes.all.current": 100},
                             empty=lambda *shape: Storage(), synchronize=lambda: None)
    model = SimpleNamespace(modules=lambda: layers)
    pool = PagedKVPool(None, cfg, model, 1, device, fixed_blocks=10)
    pool.start()
    assert cfg.num_kvcache_blocks == 10
    pool.close()
    assert all(layer.k_cache is old_k and layer.v_cache is old_v for layer in layers)
    oversized = PagedKVPool(None, cfg, model, 1, device, fixed_blocks=100)
    with pytest.raises(ValueError, match="preserve logical KV capacity"):
        oversized.start()
    assert cfg.num_kvcache_blocks == 10
