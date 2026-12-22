import asyncio

from contextlib import asynccontextmanager

from fastapi import FastAPI

from apps.maitrx.routes.llm import router as llm_router
from apps.maitrx.routes.tts import router as tts_router
from apps.maitrx.routes.stt import router as stt_router
from apps.maitrx.routes.faceswap import router as faceswap_router
from apps.maitrx.routes.health import router as health_router
from apps.maitrx.routes.models import router as models_router
from apps.maitrx.routes.dashboard import router as dashboard_router

from apps.maitrx.managers.model_monitor import model_monitor


@asynccontextmanager
async def lifespan(app: FastAPI):

    stop_event = asyncio.Event()

    monitor_task = asyncio.create_task(
        model_monitor.run(stop_event)
    )

    try:

        yield

    finally:

        stop_event.set()

        await monitor_task


app = FastAPI(
    title="Maitrx API",
    description="Serveur d'inférence IA",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(llm_router)
app.include_router(tts_router)
app.include_router(stt_router)
app.include_router(faceswap_router)
app.include_router(health_router)
app.include_router(models_router)
app.include_router(dashboard_router)


@app.get("/")
async def root():

    return {
        "message": "Maitrx API opérationnelle"
    }