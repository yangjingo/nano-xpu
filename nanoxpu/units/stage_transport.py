# Declarative Unit manifest. Read as a literal, never imported.
{"id":"stage_transport","kind":"state","impl":"injected.connector","provides":["kv.transfer@1"],"requires":["stage.model@1","stage.scheduler@1"],"owner":"stage-engine","tests":["tests/kv","tests/engine/test_stage_engine.py"],"sources":["nanoxpu/kv/connector.py","nanoxpu/kv/descriptor.py"]}
