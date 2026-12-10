# Declarative Unit manifest. Read as a literal, never imported.
{"id":"step","kind":"logic","impl":"nanoxpu.engine.step.StepExecutor","provides":["exec.step@1"],"requires":["model.exec@1","sample.tokens@1","kv.physical@1","platform.device@1","exec.batch@1","exec.graph@1"],"tests":["tests/test_step_atom.py"],"sources":["nanoxpu/engine/step.py"]}
