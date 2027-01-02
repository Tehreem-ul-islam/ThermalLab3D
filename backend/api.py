"""Single-user loopback API. Only known assets and generated run files are served."""
import json
import logging
import os
import threading
from pathlib import Path
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .models import Config, devices
from .train import Stopped, restore, section, train

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("EIGENFLUX_RUNS", ROOT/"runs"))
torch.set_num_threads(min(4, torch.get_num_threads()))
app = FastAPI(title="EigenFlux 3D PINN")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
EXAMPLES = {"demo-heat": ROOT/"examples"/"heat", "demo-flow": ROOT/"examples"/"flow"}
lock = threading.Lock()
jobs = {}
stops = {}


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "Open the local app to train."}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return FileResponse(ROOT/"EigenFlux-3D-PINN.html")


@app.get("/api/device")
def hardware():
    return {"devices": devices(), "torch": str(torch.__version__)}


def saved():
    paths = dict(EXAMPLES)
    paths.update({p.parent.name: p.parent for p in sorted(RUNS.glob("*/result.json"),
                  key=lambda p: p.stat().st_mtime) if len(p.parent.name) == 32})
    return {key: json.loads((path/"result.json").read_text()) for key, path in paths.items()
            if (path/"result.json").is_file() and (path/"weights.pt").is_file()}


@app.get("/api/runs")
def runs():
    with lock:
        records = {**saved(), **jobs}
        return [{"id": key, "phase": data["phase"], "problem": data["config"]["problem"]}
                for key, data in records.items()]


def worker(key, cfg, event):
    def update(state):
        with lock:
            jobs[key] = state
    try:
        train(cfg, RUNS/key, update, event.is_set)
    except Stopped:
        update({**jobs[key], "phase": "cancelled"})
    except Exception as exc:
        logging.exception("Training failed")
        update({**jobs[key], "phase": "error", "error": str(exc)[:300]})
    finally:
        with lock:
            stops.pop(key, None)


@app.post("/api/runs", status_code=202)
def start(cfg: Config):
    if cfg.device != "auto" and cfg.device not in devices():
        raise HTTPException(422, "Selected accelerator unavailable.")
    with lock:
        if stops:
            raise HTTPException(409, "Another run is active. Wait or cancel it first.")
        key = uuid4().hex
        stops[key] = threading.Event()
        jobs[key] = {"phase": "queued", "config": cfg.model_dump(mode="json"), "step": 0}
        threading.Thread(target=worker, args=(key, cfg, stops[key]), daemon=True).start()
    return {"id": key}


@app.get("/api/runs/{key}")
def status(key: str):
    if key not in EXAMPLES and (len(key) != 32 or any(c not in "0123456789abcdef" for c in key)):
        raise HTTPException(404, "Unknown run.")
    with lock:
        if key in jobs:
            return jobs[key]
        path = EXAMPLES.get(key, RUNS/key)/"result.json"
        if path.is_file():
            return json.loads(path.read_text())
    raise HTTPException(404, "Unknown run.")


@app.post("/api/runs/{key}/cancel")
def cancel(key: str):
    with lock:
        if key not in stops:
            raise HTTPException(409, "Run is no longer active.")
        stops[key].set()
    return {"stopping": True}


def checkpoint(key):
    if not status(key).get("saved_step"):
        raise HTTPException(409, "No checkpoint available yet.")
    return EXAMPLES.get(key, RUNS/key)/"weights.pt"


@app.get("/api/runs/{key}/weights")
def weights(key: str):
    label = key if key in EXAMPLES else key[:8]
    return FileResponse(checkpoint(key), filename=f"eigenflux-{label}.pt")


@app.get("/api/runs/{key}/section")
def slice_xy(key: str, time: float = Query(1, ge=0, le=1), z: float = Query(.5, ge=0, le=1)):
    return section(restore(checkpoint(key)), time, z)
