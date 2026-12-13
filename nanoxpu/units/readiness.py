# Declarative Unit manifest. Read as a literal, never imported.
{"id":"readiness","kind":"state","impl":"nanoxpu.deployment.readiness.ReadinessClient","provides":["control.http@1"],"owner":"controller","tests":["tests/deployment/test_controller.py"],"sources":["nanoxpu/deployment/readiness.py"]}
