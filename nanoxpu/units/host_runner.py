# Declarative Unit manifest. Read as a literal, never imported.
{"id":"host_runner","kind":"state","impl":"nanoxpu.engine.model_runner.ModelRunner","provides":["host.runner@1"],"requires":["host.workers@1"],"owner":"llm-engine","tests":["tests/test_host_atoms.py"],"sources":["nanoxpu/engine/model_runner.py"]}
