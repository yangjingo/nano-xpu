# Declarative Unit manifest. Read as a literal, never imported.
{"id":"stage_quarantine","kind":"state","impl":"nanoxpu.kv.quarantine.StageQuarantine","provides":["kv.quarantine@1"],"requires":["kv.transfer@1","stage.model@1","stage.scheduler@1"],"owner":"stage-engine","tests":["tests/engine/test_stage_engine.py"],"sources":["nanoxpu/kv/quarantine.py"]}
