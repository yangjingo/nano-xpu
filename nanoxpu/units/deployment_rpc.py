# Declarative Unit manifest. Read as a literal, never imported.
{"id":"deployment_rpc","kind":"logic","impl":"nanoxpu.deployment.ssh.SSHExecutor","provides":["control.rpc@1"],"tests":["tests/deployment/test_controller.py","tests/test_cli.py"],"sources":["nanoxpu/deployment/ssh.py"]}
