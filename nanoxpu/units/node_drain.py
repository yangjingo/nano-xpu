# Declarative Unit manifest. Read as a literal, never imported.
{"id":"node_drain","kind":"logic","impl":"nanoxpu.deployment.node_drain.drain_worker","provides":["node.drain@1"],"requires":["node.status@1"],"tests":["tests/deployment/test_processes.py","tests/deployment/test_evolution.py"],"sources":["nanoxpu/deployment/node_drain.py","nanoxpu/deployment/helper.py"]}
