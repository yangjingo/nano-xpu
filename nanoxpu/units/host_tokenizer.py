# Declarative Unit manifest. Read as a literal, never imported.
{"id":"host_tokenizer","kind":"state","impl":"transformers.AutoTokenizer","provides":["host.tokenizer@1"],"requires":["host.runner@1"],"owner":"llm-engine","tests":["tests/test_host_atoms.py"],"sources":["nanoxpu/engine/llm_engine.py"]}
