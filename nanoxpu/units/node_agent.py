# Declarative Unit manifest. Read as a literal, never imported.
{"id":"node_agent","kind":"logic","impl":"nanoxpu.deployment.helper.NodeAgent","provides":["node.dispatch@1"],"requires":["node.root@1","node.preflight@1","node.status@1","node.start@1","node.stop@1","node.logs@1","node.snapshot@1"],"tests":["tests/deployment/test_processes.py"],"sources":["nanoxpu/deployment/helper.py"]}
