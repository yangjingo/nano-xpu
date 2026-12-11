# Declarative Unit manifest. Read as a literal, never imported.
{"id":"collective","kind":"logic","impl":"nanoxpu.layers.dense_ops.TorchCollective","provides":["collective.tp@1"],"requires":["platform.cuda.lifecycle@1"],"capabilities":["cuda"],"tests":["tests/test_dense_atoms.py"],"sources":["nanoxpu/layers/dense_ops.py","nanoxpu/layers/linear.py","nanoxpu/layers/embed_head.py"]}
