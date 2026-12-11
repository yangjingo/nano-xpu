# Declarative Unit manifest. Read as a literal, never imported.
{"id":"sampler","kind":"logic","impl":"nanoxpu.layers.sampler.Sampler","provides":["sample.tokens@1"],"requires":["platform.device@1"],"sources":["nanoxpu/layers/sampler.py"],"capabilities":["cpu"],"tests":["tests/manual/real_cpu.py"]}
