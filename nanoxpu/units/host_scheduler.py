# Declarative Unit manifest. Read as a literal, never imported.
{"id":"host_scheduler","kind":"logic","impl":"nanoxpu.engine.scheduler.Scheduler","provides":["host.scheduler@1"],"requires":["host.runner@1","host.tokenizer@1"],"tests":["tests/engine"],"sources":["nanoxpu/engine/scheduler.py"]}
