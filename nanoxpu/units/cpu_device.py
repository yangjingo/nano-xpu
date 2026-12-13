# Declarative Unit manifest. Read as a literal, never imported.
{"id":"cpu_device","kind":"logic","impl":"nanoxpu.vendor.cpu.CPUDeviceOps","provides":["platform.device@1"],"capabilities":["cpu"],"tests":["tests/test_atoms.py"],"sources":["nanoxpu/vendor/cpu.py"]}
