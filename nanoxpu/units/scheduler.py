# Declarative Unit manifest. Read as a literal, never imported.
{"id":"scheduler","kind":"logic","impl":"nanoxpu.engine.scheduler.Scheduler","provides":["sched.step@1"],"requires":["kv.blocks@1","sched.prefill@1","sched.requests@1","sched.decode@1"],"tests":["tests/engine"],"sources":["nanoxpu/engine/scheduler.py"]}
