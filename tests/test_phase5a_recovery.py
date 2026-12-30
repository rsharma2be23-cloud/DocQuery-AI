import asyncio
from threading import Event

import pytest

from backend.main import Executor
from backend.services import cancellation
from backend.workspaces import ServiceError


def test_timeout_signals_running_worker_and_releases_after_return():
    entered = Event()
    permitted_to_exit = Event()
    saw_signal = Event()
    executor = Executor(1, 0)

    def work():
        signal = cancellation.request.get()
        entered.set()
        assert signal.wait(2)
        saw_signal.set()
        assert permitted_to_exit.wait(2)
        cancellation.checkpoint()

    async def scenario():
        task = asyncio.create_task(executor.call(work, timeout=0.1))
        assert await asyncio.to_thread(entered.wait, 1)
        with pytest.raises(ServiceError, match="request_deadline"):
            await task
        assert await asyncio.to_thread(saw_signal.wait, 1)
        with pytest.raises(ServiceError, match="request_queue_full"):
            await executor.call(lambda: None)

    try:
        asyncio.run(scenario())
    finally:
        permitted_to_exit.set()
        executor.pool.shutdown(wait=True)
    assert executor.inflight == 0
