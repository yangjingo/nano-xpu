"""Exercise recovery fingerprints without importing a tensor runtime."""
from copy import deepcopy

import pytest

from nanoxpu.trial import digest, startup_fields, validate_recovery


@pytest.mark.parametrize("change,reason", [
    ("threads", "hardware.threads"), ("cpu_capability", "hardware.cpu_capability"),
    ("model", "model"), ("packages", "packages"), ("source", "source"), ("locks", "locks"),
    ("python", "python"), ("cpu_kv_blocks", "launch.cpu_kv_blocks"), ("trials", "trials"),
    ("digest", "startup"), ("missing", "startup"), ("launch_extra", "launch"),
])
def test_recovery_fails_closed_with_field_names_not_values(change, reason):
    previous = {"hardware": {"threads": 4, "cpu_capability": "AVX2"}, "model": {"model": "weight-id"},
                "source": "source-id", "packages": {"torch": "pinned"}, "locks": {}, "python": "3.12"}
    launch = {"cpu_kv_blocks": 8, "device": "cpu"}
    trials = {"base": "a" * 64, "target": "b" * 64}
    context = {"startup": digest(previous), "fields": startup_fields(previous), "launch": launch.copy()}
    validate_recovery(context, trials, previous, launch)
    current = deepcopy(previous)
    if change in current["hardware"]:
        current["hardware"][change] = 1 if change == "threads" else "private-value"
    elif change == "cpu_kv_blocks":
        launch[change] += 1
    elif change == "trials":
        trials = None
    elif change == "digest":
        context["startup"] = "invalid"
    elif change == "missing":
        del context["fields"]
        validate_recovery(context, trials, previous, launch)
        current["source"] = "private-value"
    elif change == "launch_extra":
        context["launch"]["unexpected"] = "private-value"
    else:
        current[change] = "private-value"
    with pytest.raises(ValueError, match="execution context mismatch") as rejected:
        validate_recovery(context, trials, current, launch)
    assert reason in str(rejected.value) and "private-value" not in str(rejected.value)
