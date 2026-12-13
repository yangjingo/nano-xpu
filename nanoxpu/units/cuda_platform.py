# Declarative Unit manifest. Read as a literal, never imported.
{"id":"cuda_platform","kind":"state","impl":"nanoxpu.platform.CUDAPlatform","provides":["platform.cuda.lifecycle@1"],"owner":"model-runner","capabilities":["cuda"],"tests":["tests/test_atoms.py"],"sources":["nanoxpu/platform.py"]}
