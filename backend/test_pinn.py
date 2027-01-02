import time

import pytest
import numpy as np
import tensorflow as tf
from fastapi.testclient import TestClient

from . import api
from .models import Config, PINN, Solid, objective, reference, residual
from .train import Stopped, train


@pytest.mark.parametrize("case", ["sine", "offset", "focus", "flow"])
def test_analytical_fields_satisfy_equations(case):
    cfg = Config(problem="flow") if case == "flow" else Config(solid=Solid(shape=case))
    net = PINN(cfg)

    class Exact:
        def __call__(self, x):
            truth = reference(cfg, x)
            return (truth-cfg.solid.wall)/net.scale if net.heat else truth

    model = Exact()
    model.cfg, model.heat, model.scale = cfg, net.heat, net.scale
    x = tf.random.stateless_uniform((17, 4), [42, 0], dtype=tf.float64)
    assert tf.reduce_max(tf.abs(residual(model, x))) < 1e-11
    assert objective(model, x) < 1e-20


@pytest.mark.parametrize("problem", ["heat", "flow"])
def test_hard_constraints_and_gradients(problem):
    cfg = Config(problem=problem)
    model = PINN(cfg)
    x = np.random.default_rng(77).random((19, 4), dtype=np.float32)
    with tf.GradientTape() as tape:
        loss = objective(model, tf.constant(x))
    grads = tape.gradient(loss, model.trial.trainable_variables)
    assert all(g is not None and np.isfinite(g.numpy()).all() for g in grads)
    for j in range(3):
        edge = x.copy()
        edge[:, j] = 0.
        left = model.physical(edge)
        edge[:, j] = 1.
        np.testing.assert_allclose(left, model.physical(edge), atol=2e-5)
        if model.heat:
            np.testing.assert_allclose(left, cfg.solid.wall, atol=2e-5)
    x[:, 3] = 0.
    np.testing.assert_allclose(model.physical(x), reference(cfg, x), atol=2e-5)


def verify_saved(path, cfg, state):
    # Loading with the standard Keras API must not require project-specific classes.
    model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
    samples = np.random.default_rng(cfg.seed).random((512, 4), dtype=np.float32)
    errors = model(samples)-reference(cfg, samples)
    rmse = tf.sqrt(tf.reduce_mean(tf.square(errors), axis=0)).numpy()
    np.testing.assert_allclose(rmse, state["metrics"]["rmse"], atol=2e-5)


@pytest.mark.parametrize("problem", ["heat", "flow"])
def test_optimizers_checkpoint_and_replay(tmp_path, problem):
    cfg = Config(problem=problem, adam=10, lbfgs=3, points=64, width=16, device="cpu")
    events = []
    state = train(cfg, tmp_path, events.append)
    assert set(e["phase"] for e in events) == {"Adam", "L-BFGS", "complete"}
    assert state["saved_step"] == len(state["history"]) == 13
    assert state["history"][-1] < state["history"][0]
    verify_saved(tmp_path/"model.keras", cfg, state)


def test_cancellation(tmp_path):
    with pytest.raises(Stopped):
        train(Config(adam=3, device="cpu"), tmp_path, cancelled=lambda: True)
    assert not (tmp_path/"result.json").exists()


def test_http_lifecycle_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "RUNS", tmp_path)
    monkeypatch.setattr(api, "jobs", {})
    monkeypatch.setattr(api, "EXAMPLES", {})
    client = TestClient(api.app)
    assert "Deep PINN" in client.get("/").text
    assert client.get("/api/device").json()["tensorflow"] == tf.__version__
    assert client.post("/api/runs", json={"points": 0}).status_code == 422
    assert client.post("/api/runs", json={}, headers={"Origin": "https://example.org"}).status_code == 403
    response = client.post("/api/runs", json={"adam": 2, "lbfgs": 1, "points": 32, "device": "cpu"})
    assert response.status_code == 202
    path = "/api/runs/"+response.json()["id"]
    for _ in range(600):
        data = client.get(path).json()
        if data["phase"] in ("error", "complete") and not api.stops:
            break
        time.sleep(.05)
    assert data["phase"] == "complete", data
    api.jobs.clear()
    assert len(client.get("/api/runs").json()) == 1
    download = client.get(path+"/weights")
    assert ".keras" in download.headers["content-disposition"]
    assert download.content == next(tmp_path.glob("*/model.keras")).read_bytes()
    field = client.get(path+"/section?time=0&z=0.5").json()
    assert len(field["predicted"]) == field["n"]**2
    assert field["predicted"][840][0] == pytest.approx(80.)
    assert client.get(path+"/section?time=2").status_code == 422
    assert client.get("/api/runs/unknown/weights").status_code == 404


@pytest.mark.parametrize("problem", ["heat", "flow"])
def test_shipped_checkpoint(problem):
    folder = api.EXAMPLES["demo-"+problem]
    check = api.status("demo-"+problem)
    assert check["step"] == 950
    verify_saved(folder/"model.keras", Config.model_validate(check["config"]), check)
