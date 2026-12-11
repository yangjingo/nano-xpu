# Declarative Unit manifest. Read as a literal, never imported.
{"id":"cpu_gqa","kind":"logic","impl":"nanoxpu.vendor.cpu.CPUAttentionOps","provides":["attention.gqa@1"],"requires":["platform.device@1"],"capabilities":["cpu"],"tests":["tests/manual/real_cpu.py"],"sources":["nanoxpu/vendor/cpu.py","nanoxpu/layers/attention_ops.py","nanoxpu/layers/attention.py"]}
