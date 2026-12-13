from nanoxpu.atom_catalog import cuda_execution_plan
from nanoxpu.layers.ffn_executor import LocalFFNExecutor


def test_local_ffn_preserves_owned_mlp_and_input():
    calls = []
    hidden, output = object(), object()

    def mlp(value):
        calls.append(value)
        return output

    assert LocalFFNExecutor().execute(3, mlp, hidden) is output
    assert calls == [hidden]


def test_dense_ffn_contract_is_in_execution_plan():
    assert any(a.provides == ("ffn.dense@1",) for a in cuda_execution_plan().atoms)
