# Declarative Unit manifest. Read as a literal, never imported.
{"id":"request_codec","kind":"logic","impl":"nanoxpu.server.codec.RequestCodec","provides":["frontend.codec@1"],"tests":["tests/server/test_stage_http.py"],"sources":["nanoxpu/server/codec.py","nanoxpu/server/schema.py"]}
