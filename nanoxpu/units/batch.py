# Declarative Unit manifest. Read as a literal, never imported.
{"id":"batch","kind":"logic","impl":"nanoxpu.engine.batch.BatchBuilder","provides":["exec.batch@1"],"requires":["platform.device@1"],"tests":["tests/test_batch_atom.py"],"sources":["nanoxpu/engine/batch.py","nanoxpu/utils/context.py"]}
