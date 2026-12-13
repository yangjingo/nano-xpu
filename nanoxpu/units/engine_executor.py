# Declarative Unit manifest. Read as a literal, never imported.
{"id":"engine_executor","kind":"state","impl":"concurrent.futures.ThreadPoolExecutor","provides":["frontend.executor@1"],"owner":"event-loop","tests":["tests/server/test_app.py"],"sources":["nanoxpu/server/app.py"]}
