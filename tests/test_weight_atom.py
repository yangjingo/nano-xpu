import pytest

from nanoxpu.engine.weights import ModelWeights
from nanoxpu.atom_catalog import cuda_execution_plan


def test_weight_owner_loads_and_fences_before_release():
    obj, events = object(), []
    owner = ModelWeights(lambda: obj, lambda m, p: events.append(("load", m, p)),
                         "model", lambda: events.append("fence"))
    owner.start()
    assert owner.model is obj and events == [("load", obj, "model")]
    owner.close()
    assert owner.model is None and events[-1] == "fence"
    owner.close()
    assert events.count("fence") == 1


def test_partial_weight_load_failure_remains_owned_until_fenced():
    def fail(m, p):
        raise RuntimeError("load failed")

    owner = ModelWeights(object, fail, "model", lambda: None)
    with pytest.raises(RuntimeError, match="load failed"):
        owner.start()
    assert owner.model is not None
    owner.close()
    assert owner.model is None


def test_model_weights_and_execution_have_separate_dependencies():
    atoms = {a.id: a for a in cuda_execution_plan().atoms}
    assert atoms["model_weights"].kind == "state"
    assert set(atoms["model_weights"].requires) == {"platform.cuda.lifecycle@1", "platform.device@1"}
    assert {"model.weights@1", "attention.gqa@1", "ffn.dense@1"} <= set(atoms["model_exec"].requires)
