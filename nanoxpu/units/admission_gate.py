# Declarative Unit manifest. Read as a literal, never imported.
{"id":"admission_gate","kind":"state","impl":"nanoxpu.server.admission.AdmissionGate","provides":["frontend.gate@1"],"owner":"event-loop","tests":["tests/server/test_app.py"],"sources":["nanoxpu/server/admission.py"]}
