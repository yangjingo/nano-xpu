# Declarative Unit manifest. Read as a literal, never imported.
{"id":"physical_kv","kind":"state","impl":"nanoxpu.kv.storage.PagedKVPool","provides":["kv.physical@1"],"requires":["platform.device@1","model.weights@1","exec.warmup@1"],"owner":"model-runner","capabilities":["cuda"],"tests":["tests/test_physical_kv_atom.py"],"sources":["nanoxpu/kv/storage.py"]}
