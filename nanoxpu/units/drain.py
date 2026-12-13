# Declarative Unit manifest. Read as a literal, never imported.
{"id":"drain","kind":"logic","impl":"nanoxpu.server.drain.Drain","provides":["frontend.drain@1"],"requires":["frontend.gate@1"],"tests":["tests/server/test_drain.py","tests/server/test_app.py","tests/server/test_stream.py"],"sources":["nanoxpu/server/drain.py"]}
