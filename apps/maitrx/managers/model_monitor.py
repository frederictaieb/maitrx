import asyncio

from apps.maitrx.config import (
    MODEL_IDLE_TIMEOUTS,
    MODEL_MONITOR_INTERVAL,
)

from apps.maitrx.managers.ai_manager import ai_manager
from apps.maitrx.managers.model_manager import model_manager

from apps.shared.logger import get_logger


logger = get_logger(__name__)


class ModelMonitor:

    async def check_models(self) -> None:

        if not ai_manager.is_idle():
            return

        for model_name, timeout in MODEL_IDLE_TIMEOUTS.items():

            if timeout <= 0:
                continue

            if not ai_manager.is_idle():
                return

            idle_seconds = ai_manager.get_idle_seconds(
                model_name
            )

            if idle_seconds is None:
                continue

            if idle_seconds < timeout:
                continue

            try:

                async with ai_manager.execute(
                    f"auto_unload:{model_name}"
                ):

                    status = await model_manager.get_model_status(
                        model_name
                    )

                    if status.get("loaded") is False:

                        ai_manager.forget(model_name)

                        continue

                    if status.get("loaded") is not True:

                        continue

                    logger.info(
                        "[MODEL MONITOR] Auto unloading %s "
                        "after %.2f seconds of inactivity",
                        model_name,
                        idle_seconds,
                    )

                    status = await model_manager.unload(
                        model_name
                    )

                    if status.get("loaded") is False:

                        ai_manager.forget(
                            model_name
                        )

                        logger.info(
                            "[MODEL MONITOR] %s unloaded",
                            model_name,
                        )

                    else:

                        logger.warning(
                            "[MODEL MONITOR] Unable to confirm "
                            "unloading of %s",
                            model_name,
                        )

            except Exception:

                logger.exception(
                    "[MODEL MONITOR] Failed to unload %s",
                    model_name,
                )

    async def run(
        self,
        stop_event: asyncio.Event,
    ) -> None:

        logger.info(
            "[MODEL MONITOR] Started, interval=%s seconds",
            MODEL_MONITOR_INTERVAL,
        )

        try:

            while not stop_event.is_set():

                try:

                    await asyncio.wait_for(
                        stop_event.wait(),
                        timeout=MODEL_MONITOR_INTERVAL,
                    )

                except TimeoutError:

                    await self.check_models()

        finally:

            logger.info(
                "[MODEL MONITOR] Stopped"
            )


model_monitor = ModelMonitor()