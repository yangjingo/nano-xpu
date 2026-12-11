# Declarative Unit manifest. Read as a literal, never imported.
{"id":"service_engine","kind":"state","impl":"injected.engine","provides":["service.engine@1"],"owner":"engine-thread","tests":["tests/server/test_engine.py","tests/engine/test_stage_engine.py"],"sources":["nanoxpu/server/engine.py","nanoxpu/engine/stage_engine.py"]}
