# Declarative Unit manifest. Read as a literal, never imported.
{"id":"controller","kind":"logic","impl":"nanoxpu.deployment.controller.Controller","provides":["control.deploy@1"],"requires":["control.ledger@1","control.rpc@1","control.http@1","architecture.topology@1","router.adapter@1"],"tests":["tests/deployment/test_controller.py"],"sources":["nanoxpu/deployment/controller.py"]}
