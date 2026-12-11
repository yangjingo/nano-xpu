# Declarative Unit manifest. Read as a literal, never imported.
{"id":"host_workers","kind":"state","impl":"nanoxpu.engine.process_lifecycle.WorkerProcesses","provides":["host.workers@1"],"owner":"llm-engine","tests":["tests/engine/test_process_lifecycle.py"],"sources":["nanoxpu/engine/process_lifecycle.py"]}
