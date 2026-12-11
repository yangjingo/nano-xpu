import subprocess
import sys


def test_step_context_and_graph_contract_do_not_import_torch():
    code = """
import sys
from nanoxpu.engine.cuda_graph import graph_buckets
from nanoxpu.utils.context import get_context, set_context, reset_context
assert graph_buckets(3) == [1, 2, 3]
set_context(True, max_seqlen_q=7)
assert get_context().max_seqlen_q == 7
reset_context()
assert get_context().max_seqlen_q == 0
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15)
