import asyncio
import pytest
from nanoxpu.server.admission import AdmissionGate, AdmissionClosed, AdmissionBusy


def test_admission_gate_owns_slot_until_task_completion():
    async def scenario():
        gate = AdmissionGate()
        with pytest.raises(AdmissionClosed):
            gate.claim(lambda: asyncio.sleep(0))
        gate.ready = True
        finish = asyncio.Event()
        task = gate.claim(finish.wait)
        with pytest.raises(AdmissionBusy):
            gate.claim(lambda: asyncio.sleep(0))
        gate.close()
        assert gate.active is task
        with pytest.raises(AdmissionClosed):
            gate.claim(lambda: asyncio.sleep(0))
        finish.set()
        await task
        await asyncio.sleep(0)
        assert gate.active is None
        assert gate.fail() and not gate.fail()
    asyncio.run(scenario())
