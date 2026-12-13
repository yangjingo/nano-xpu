# Declarative Unit manifest. Read as a literal, never imported.
{"id":"deployment_ledger","kind":"state","impl":"nanoxpu.deployment.ledger.DeploymentLedger","provides":["control.ledger@1"],"owner":"controller","tests":["tests/deployment/test_controller.py"],"sources":["nanoxpu/deployment/ledger.py","nanoxpu/deployment/state.py"]}
