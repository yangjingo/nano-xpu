# Declarative Unit manifest. Read as a literal, never imported.
{"id":"stage_scheduler","kind":"logic","impl":"nanoxpu.engine.scheduler.Scheduler","provides":["stage.scheduler@1"],"requires":["stage.model@1"],"tests":["tests/engine"],"sources":["nanoxpu/engine/scheduler.py","nanoxpu/engine/stage_engine.py"]}
