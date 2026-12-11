# Declarative Unit manifest. Read as a literal, never imported.
{"id":"warmup","kind":"logic","impl":"nanoxpu.engine.warmup.WorkerWarmup","provides":["exec.warmup@1"],"requires":["platform.device@1","exec.batch@1","model.exec@1","sample.tokens@1"],"tests":["tests/test_worker_composition.py"],"sources":["nanoxpu/engine/warmup.py"]}
