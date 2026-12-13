# Declarative Unit manifest. Read as a literal, never imported.
{"id":"engine_service","kind":"logic","impl":"nanoxpu.server.app.EngineService","provides":["frontend.service@1"],"requires":["frontend.gate@1","frontend.drain@1","frontend.executor@1","frontend.codec@1"],"tests":["tests/server/test_app.py"],"sources":["nanoxpu/server/app.py"]}
