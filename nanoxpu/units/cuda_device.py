# Declarative Unit manifest. Read as a literal, never imported.
{"id":"cuda_device","kind":"logic","impl":"nanoxpu.platform.CUDADeviceOps","provides":["platform.device@1"],"requires":["platform.cuda.lifecycle@1"],"capabilities":["cuda"],"tests":["tests/test_device_atom.py"],"sources":["nanoxpu/platform.py"]}
