# Declarative Unit manifest. Read as a literal, never imported.
{"id":"sampler","kind":"logic","impl":"nanoxpu.layers.sampler.Sampler","provides":["sample.tokens@1"],"requires":["platform.cuda.lifecycle@1"],"capabilities":["cuda"],"tests":["tests/test_step_atom.py"],"sources":["nanoxpu/layers/sampler.py"]}
