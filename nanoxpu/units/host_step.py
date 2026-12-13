# Declarative Unit manifest. Read as a literal, never imported.
{"id":"host_step","kind":"logic","impl":"nanoxpu.engine.host_step.HostStep","provides":["host.step@1"],"requires":["host.runner@1","host.scheduler@1"],"tests":["tests/test_host_atoms.py"],"sources":["nanoxpu/engine/host_step.py","nanoxpu/engine/llm_engine.py"]}
