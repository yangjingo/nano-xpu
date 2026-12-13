# Declarative Unit manifest. Read as a literal, never imported.
{"id":"stage_lease","kind":"state","impl":"nanoxpu.kv.leases.LeaseTable","provides":["kv.lease@1"],"requires":["kv.transfer@1","stage.scheduler@1","kv.quarantine@1"],"owner":"stage-engine","tests":["tests/kv","tests/engine/test_stage_engine.py"],"sources":["nanoxpu/kv/leases.py"]}
