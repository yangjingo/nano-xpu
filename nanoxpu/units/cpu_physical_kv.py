# Declarative Unit manifest. Read as a literal, never imported.
{"id":"physical_kv","kind":"state","impl":"nanoxpu.kv.storage.PagedKVPool","provides":["kv.physical@1"],"requires":["platform.device@1","model.weights@1","exec.warmup@1"],"startup_only":["exec.warmup@1"],"owner":"model-runner","sources":["nanoxpu/kv/storage.py"],"capabilities":["cpu"],"tests":["tests/manual/real_cpu.py"]}
