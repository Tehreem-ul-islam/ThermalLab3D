import time

import pytest
import torch
from fastapi.testclient import TestClient

from . import api
from .models import Config, PINN, Solid, objective, reference, residual
from .train import Stopped, restore, train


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
    x = torch.rand(17, 4, dtype=torch.float64)
    assert residual(model, x).abs().max() < 1e-11
    assert objective(model, x) < 1e-20


@pytest.mark.parametrize("problem", ["heat", "flow"])
def test_hard_constraints_and_gradients(problem):
    cfg = Config(problem=problem)
    model = PINN(cfg).double()
    x = torch.rand(19, 4, dtype=torch.float64)
    objective(model, x).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    for j in range(3):
        x[:, j] = 0.
        left = model.physical(x)
        x[:, j] = 1.
        assert torch.allclose(left, model.physical(x), atol=1e-10)
        if model.heat:
            assert torch.allclose(left, torch.full_like(left, cfg.solid.wall))
        x[:, j] = torch.rand(len(x))
    x[:, 3] = 0.
    assert torch.allclose(model.physical(x), reference(cfg, x), atol=1e-10)


@pytest.mark.parametrize("problem", ["heat", "flow"])
def test_optimizers_checkpoint_and_replay(tmp_path, problem):
    cfg = Config(problem=problem, adam=10, lbfgs=3, points=64, width=16, device="cpu")
    events = []
    state = train(cfg, tmp_path, events.append)
    assert set(e["phase"] for e in events) == {"Adam", "L-BFGS", "complete"}
    assert state["saved_step"] == len(state["history"]) == 13
    assert state["history"][-1] < state["history"][0]
    model = restore(tmp_path/"weights.pt")
    samples = torch.rand(512, 4, generator=torch.Generator().manual_seed(cfg.seed))
    error = (model.physical(samples)-reference(cfg, samples)).square().mean(0).sqrt()
    assert error.tolist() == pytest.approx(state["metrics"]["rmse"], abs=1e-5)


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
    assert "cpu" in client.get("/api/device").json()["devices"]
    assert client.post("/api/runs", json={"points": 0}).status_code == 422
    assert client.post("/api/runs", json={}, headers={"Origin": "https://example.org"}).status_code == 403
    response = client.post("/api/runs", json={"adam": 2, "lbfgs": 1, "points": 32, "device": "cpu"})
    assert response.status_code == 202
    path = "/api/runs/"+response.json()["id"]
    for _ in range(200):
        data = client.get(path).json()
        if data["phase"] in ("error", "complete") and not api.stops:
            break
        time.sleep(.05)
    assert data["phase"] == "complete", data
    api.jobs.clear()
    assert len(client.get("/api/runs").json()) == 1
    assert client.get(path+"/weights").content == next(tmp_path.glob("*/weights.pt")).read_bytes()
    field = client.get(path+"/section?time=0&z=0.5").json()
    assert len(field["predicted"]) == field["n"]**2
    assert field["predicted"][840][0] == pytest.approx(80.)
    assert client.get(path+"/section?time=2").status_code == 422
    assert client.get("/api/runs/unknown/weights").status_code == 404


@pytest.mark.parametrize("problem", ["heat", "flow"])
def test_shipped_checkpoint(problem):
    folder = api.EXAMPLES["demo-"+problem]
    model = restore(folder/"weights.pt")
    check = api.status("demo-"+problem)
    assert check["step"] == 950
    x = torch.rand(512, 4, generator=torch.Generator().manual_seed(model.cfg.seed))
    rmse = (model.physical(x)-reference(model.cfg, x)).square().mean(0).sqrt()
    assert rmse.tolist() == pytest.approx(check["metrics"]["rmse"], abs=2e-5)
