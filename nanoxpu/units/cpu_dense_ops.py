# Declarative Unit manifest. Read as a literal, never imported.
{"id":"dense_ops","kind":"logic","impl":"nanoxpu.layers.dense_ops.TorchDense","provides":["linear.dense@1"],"requires":["platform.device@1"],"sources":["nanoxpu/layers/dense_ops.py","nanoxpu/layers/linear.py","nanoxpu/layers/embed_head.py"],"capabilities":["cpu"],"tests":["tests/manual/real_cpu.py"]}
