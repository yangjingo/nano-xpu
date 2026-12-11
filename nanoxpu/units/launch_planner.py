# Declarative Unit manifest. Read as a literal, never imported.
{"id":"launch_planner","kind":"logic","impl":"nanoxpu.deployment.planner.LaunchPlanner","provides":["control.plan@1"],"requires":["router.adapter@1"],"tests":["tests/deployment/test_planner.py"],"sources":["nanoxpu/deployment/planner.py"]}
