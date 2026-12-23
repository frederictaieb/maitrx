import asyncio
import inspect
import time

from contextlib import asynccontextmanager
from functools import wraps

from starlette.concurrency import run_in_threadpool
from apps.shared.logger import get_logger

logger = get_logger(__name__)


class AIManager:

    MODEL_NAMES = (
        "llm",
        "tts",
        "stt",
        "faceswap",
    )

    def __init__(self):

        self._lock = asyncio.Lock()

        self.active_task = None
        self.started_at = None

        self.pending_tasks = 0

        self.last_used = {}

    # ==================================================
    # MODEL ACTIVITY
    # ==================================================

    def touch(self, model_name: str) -> None:

        self.last_used[model_name] = time.monotonic()

    def forget(self, model_name: str) -> None:

        self.last_used.pop(
            model_name,
            None,
        )

    def get_idle_seconds(
        self,
        model_name: str,
    ) -> float | None:

        last_used = self.last_used.get(
            model_name
        )

        if last_used is None:
            return None

        return round(
            time.monotonic() - last_used,
            2,
        )

    def is_idle(self) -> bool:

        return (
            not self._lock.locked()
            and self.pending_tasks == 0
        )

    # ==================================================
    # MEMORY PREPARATION
    # ==================================================

    async def prepare_memory(
        self,
        task_name: str,
    ) -> None:

        if task_name in self.MODEL_NAMES:

            model_name = task_name

        elif task_name.startswith("load:"):

            model_name = task_name.split(
                ":",
                1,
            )[1]

        else:

            return

        # Import local pour éviter les imports circulaires.
        from apps.maitrx.managers.memory_manager import (
            memory_manager,
        )

        await memory_manager.prepare(
            model_name=model_name,
            last_used=self.last_used,
        )

    # ==================================================
    # TASK EXECUTION
    # ==================================================

    @asynccontextmanager
    async def execute(self, task_name: str):

        queued_at = time.perf_counter()
        self.pending_tasks += 1

        try:

            await self._lock.acquire()

        finally:

            self.pending_tasks -= 1

        wait_seconds = time.perf_counter() - queued_at
        self.active_task = task_name
        self.started_at = time.monotonic()

        success = False
        execution_started = False

        try:

            memory_start = time.perf_counter()

            await self.prepare_memory(
                task_name
            )

            if task_name == "tts":
                logger.info(
                    "TTS_SCHEDULING wait=%.3fs memory_prepare=%.3fs",
                    wait_seconds,
                    time.perf_counter() - memory_start,
                )

            execution_started = True

            yield

            success = True

        finally:

            if (
                task_name in self.MODEL_NAMES
                and execution_started
            ):

                self.touch(task_name)

            elif (
                task_name.startswith("load:")
                and execution_started
            ):

                model_name = task_name.split(
                    ":",
                    1,
                )[1]

                self.touch(model_name)

            elif task_name.startswith("unload:"):

                if success:

                    model_name = task_name.split(
                        ":",
                        1,
                    )[1]

                    self.forget(model_name)

            self.active_task = None
            self.started_at = None

            self._lock.release()

    # ==================================================
    # DECORATOR
    # ==================================================

    def managed(self, task_name: str):

        def decorator(func):

            @wraps(func)
            async def wrapper(*args, **kwargs):

                async with self.execute(task_name):

                    if inspect.iscoroutinefunction(func):

                        return await func(
                            *args,
                            **kwargs,
                        )

                    return await run_in_threadpool(
                        func,
                        *args,
                        **kwargs,
                    )

            return wrapper

        return decorator

    # ==================================================
    # STATUS
    # ==================================================

    def get_status(self) -> dict:

        duration = None

        if self.started_at is not None:

            duration = round(
                time.monotonic() - self.started_at,
                2,
            )

        return {
            "busy": self._lock.locked(),
            "active_task": self.active_task,
            "pending_tasks": self.pending_tasks,
            "duration_seconds": duration,
            "idle_seconds": {
                model_name: self.get_idle_seconds(
                    model_name
                )
                for model_name in self.MODEL_NAMES
            },
        }


ai_manager = AIManager()
