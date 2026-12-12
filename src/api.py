"""REST API FastAPI untuk subsistem ML IoT Swam Aerator 2.0.

Endpoints:
  * POST /predict : prediksi 1 jam ke depan dari list histori (>=25 baris) atau DataAdapter.
  * GET  /health  : model_version, waktu prediksi terakhir, data_source, status retrain.
  * POST /retrain : dilindungi header X-API-Key, menjalankan training di background,
                    menulis artefak atomik (file sementara + os.replace), lalu reload model.

Jalankan:  uvicorn src.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import hmac
import logging
import threading
from datetime import datetime
from typing import Any

from fastapi import BackgroundTasks, Body, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from config.settings import (
    FALLBACK_MODEL_VERSION,
    HISTORY_FETCH_ROWS,
    MIN_HISTORY_ROWS,
    get_settings,
)
from src import setup_logging
from src.adapters import DataAdapter, get_adapter
from src.features import InsufficientDataError
from src.predict import Predictor
from src.train import run_training

logger = logging.getLogger(__name__)


class SensorRow(BaseModel):
    recorded_at: datetime | str
    do_level: float
    ph_level: float
    temperature: float
    aerator_status: bool | None = None


class PredictRequest(BaseModel):
    history: list[SensorRow] | None = Field(
        default=None,
        description=f"Histori per jam (minimal {MIN_HISTORY_ROWS} baris). Kosong/null -> ambil dari DataAdapter.",
    )

    @field_validator("history")
    @classmethod
    def check_min_rows_when_provided(cls, v: list[SensorRow] | None) -> list[SensorRow] | None:
        if v is not None and 0 < len(v) < MIN_HISTORY_ROWS:
            raise ValueError(f"history minimal {MIN_HISTORY_ROWS} baris (diterima {len(v)})")
        return v


class PredictionsPayload(BaseModel):
    do_level: float
    ph_level: float
    temperature: float


class PredictResponse(BaseModel):
    predicted_at: str
    target_time: str
    predictions: PredictionsPayload
    water_quality: str
    alerts: list[str]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    last_prediction_at: str | None
    data_source: str
    retrain_status: str


class RetrainResponse(BaseModel):
    status: str
    message: str


def _last_prediction_time(predictor: Predictor, adapter: DataAdapter) -> str | None:
    if predictor.last_payload is not None:
        return predictor.last_payload.get("predicted_at")
    try:
        latest = adapter.get_latest_prediction()
        return latest.get("predicted_at") if latest else None
    except Exception:  # noqa: BLE001 - /health tidak boleh crash jika DB belum siap
        logger.debug("Gagal membaca prediksi terakhir dari adapter saat /health", exc_info=True)
        return None


def create_app(adapter: DataAdapter | None = None, predictor: Predictor | None = None) -> FastAPI:
    setup_logging()
    app = FastAPI(title="IoT Swam Aerator 2.0 ML API", version="1.0.0")
    retrain_lock = threading.Lock()
    state: dict[str, Any] = {
        "retrain_status": "idle",
        "last_error": None,
        "finished_at": None,
    }

    def _adapter() -> DataAdapter:
        return adapter if adapter is not None else get_adapter()

    def _predictor() -> Predictor:
        if predictor is not None:
            return predictor
        if not hasattr(app.state, "predictor"):
            app.state.predictor = Predictor()
        return app.state.predictor

    def _retrain_job() -> None:
        try:
            metrics = run_training(adapter=_adapter(), models_dir=_predictor().models_dir)
            _predictor().reload()
            state["retrain_status"] = "succeeded"
            state["last_error"] = None
            state["finished_at"] = metrics.get("trained_at")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Background retrain gagal")
            state["retrain_status"] = "failed"
            state["last_error"] = str(exc)
            state["finished_at"] = datetime.now(get_settings().tz).replace(microsecond=0).isoformat()
        finally:
            retrain_lock.release()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        settings = get_settings()
        pred = _predictor()
        adp = _adapter()
        return HealthResponse(
            status="ok" if pred.model_loaded else "degraded",
            model_loaded=pred.model_loaded,
            model_version=pred.model_version or FALLBACK_MODEL_VERSION,
            last_prediction_at=_last_prediction_time(pred, adp),
            data_source=settings.data_source,
            retrain_status=state["retrain_status"],
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest | None = Body(default=None)) -> dict[str, Any]:
        pred = _predictor()
        try:
            if body is not None and body.history:
                rows = [r.model_dump() for r in body.history]
                return pred.predict_raw(rows)
            hist = _adapter().get_history(HISTORY_FETCH_ROWS)
            return pred.predict_history(hist)
        except InsufficientDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/retrain", response_model=RetrainResponse, status_code=202)
    def retrain(
        background_tasks: BackgroundTasks,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> RetrainResponse:
        expected = get_settings().retrain_api_key
        if not expected:
            raise HTTPException(status_code=503, detail="RETRAIN_API_KEY belum dikonfigurasi")
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="X-API-Key tidak valid")
        if not retrain_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Retrain sedang berjalan")
        state["retrain_status"] = "running"
        state["last_error"] = None
        background_tasks.add_task(_retrain_job)
        return RetrainResponse(
            status="accepted",
            message="Retrain dijadwalkan di background; model akan di-reload otomatis setelah selesai",
        )

    return app


app = create_app()
