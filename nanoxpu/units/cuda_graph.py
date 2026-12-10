# Declarative Unit manifest. Read as a literal, never imported.
{"id":"cuda_graph","kind":"artifact","impl":"nanoxpu.engine.cuda_graph.CUDAGraphRunner","provides":["exec.graph@1"],"requires":["platform.cuda.lifecycle@1","model.exec@1","kv.physical@1","platform.device@1"],"owner":"model-runner","capabilities":["cuda"],"tests":["tests/test_graph_atom.py"],"sources":["nanoxpu/engine/cuda_graph.py"]}
