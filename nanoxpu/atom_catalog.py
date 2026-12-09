"""Implemented atom catalog. Does not import device libraries."""
from nanoxpu.atoms import Atom, resolve

BLOCKS = Atom("blocks", "state", "nanoxpu.engine.block_manager.BlockManager",
              ("kv.blocks@1",), owner="scheduler", tests=("tests/engine",))
PREFILL = Atom("prefill", "logic", "nanoxpu.engine.policy.FCFSPrefill",
               ("sched.prefill@1",), tests=("tests/engine",))
SCHEDULER = Atom("scheduler", "logic", "nanoxpu.engine.scheduler.Scheduler",
                 ("sched.step@1",), ("kv.blocks@1", "sched.prefill@1"), tests=("tests/engine",))


def scheduler_plan(policy=PREFILL):
    return resolve((BLOCKS, policy, SCHEDULER))


CUDA_PLATFORM = Atom("cuda_platform", "state", "nanoxpu.platform.CUDAPlatform",
                     ("platform.cuda.lifecycle@1",), owner="model-runner",
                     capabilities=("cuda",), tests=("tests/test_atoms.py",))


def cuda_platform_plan():
    return resolve((CUDA_PLATFORM,), ("cuda",))
