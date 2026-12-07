"""Serve the research interface and its FastAPI inference endpoints."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .inference import ImageKind, InvalidImage, MAX_UPLOAD_BYTES, Predictor

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "frontend" / "dist"
LOGGER = logging.getLogger("uvicorn.error")


class GradeScore(BaseModel):
    """The model score for one possible grade."""

    grade: int = Field(ge=0, le=4)
    label: str
    score: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    """The winning grade and all five scores, in grade order."""

    grade: int = Field(ge=0, le=4)
    label: str
    scores: list[GradeScore] = Field(min_length=5, max_length=5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize once and keep the interface available if model setup fails.
    checkpoint = Path(
        os.getenv("RETINA_CHECKPOINT", str(ROOT / "checkpoints" / "retinafusion_aptos_ce_best.pt"))
    ).expanduser()
    fundus_checkpoint = Path(
        os.getenv("FUNDUS_GATE_CHECKPOINT", str(ROOT / "checkpoints" / "fundus_gate.pt"))
    ).expanduser()
    app.state.predictor = None
    try:
        app.state.predictor = Predictor(checkpoint, os.getenv("RETINA_DEVICE", "auto"), fundus_checkpoint)
    except FileNotFoundError as exc:
        LOGGER.warning("%s", exc)
    except Exception:
        LOGGER.exception("RetinaFusion checkpoint initialization failed")
    try:
        yield
    finally:
        # Release the model reference as the server shuts down.
        app.state.predictor = None


app = FastAPI(title="RetinaFusion API", lifespan=lifespan)


@app.get("/api/health")
def health(request: Request, response: Response):
    """Report whether the model is ready for inference."""
    response.headers["Cache-Control"] = "no-store"
    return {"model_ready": request.app.state.predictor is not None}


@app.post("/api/predict", response_model=Prediction)
def predict(
    request: Request,
    response: Response,
    image: Annotated[UploadFile, File()],
    image_kind: Annotated[ImageKind, Form()] = "enhanced",
):
    """Validate a multipart upload and call the model on FastAPI's worker thread."""
    response.headers["Cache-Control"] = "no-store"
    predictor = request.app.state.predictor
    try:
        if predictor is None:
            raise HTTPException(503, "Model unavailable. Check the checkpoint configuration.")
        contents = image.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The image must be 10 MiB or smaller.")
        return predictor.predict(contents, image_kind)
    except InvalidImage as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        LOGGER.exception("RetinaFusion inference failed")
        raise HTTPException(500, "The model could not process this image.") from exc
    finally:
        image.file.close()


# Serve the React build and API on the same origin after running npm run build.
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    """Return the website entry point or a build hint."""
    if (DIST / "index.html").is_file():
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})
    return JSONResponse({"detail": "Build the frontend or start Vite. See WORKFLOW.txt."}, 503)
