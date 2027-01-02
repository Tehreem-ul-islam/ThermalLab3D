"""Training, evaluation and portable, weights-only checkpoint loading."""
import json
import math
import time
from pathlib import Path

import torch

from .models import Config, PINN, devices, objective, reference, residual


class Stopped(Exception):
    pass


def restore(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = PINN(Config.model_validate(blob["config"]))
    model.load_state_dict(blob["weights"])
    return model.eval()


def evaluate(model, samples):
    eq = residual(model, samples).detach().square().mean(0).sqrt().tolist()
    with torch.no_grad():
        error = model.physical(samples)-reference(model.cfg, samples)
        rmse = error.square().mean(0).sqrt().tolist()
    if not all(map(math.isfinite, eq+rmse)):
        raise ValueError("Non-finite result. Reduce the time horizon or source strength.")
    return {"rmse": rmse, "equation_rms": eq}


def train(cfg, directory, report=lambda state: None, cancelled=lambda: False):
    """One run per directory. For inference, snapshots contain parameters and configuration."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = cfg.device
    if device == "auto":
        device = devices()[-1]
    if device not in devices():
        raise ValueError(f"{device} unavailable")
    # Generate samples on CPU for consistent inputs across accelerators.
    generator = torch.Generator().manual_seed(cfg.seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        model = PINN(cfg).to(device)
    valid = torch.rand(512, 4, generator=generator).to(device)
    history = []
    start = time.monotonic()
    config = cfg.model_dump(mode="json")
    state = dict(config=config, device=device, total=cfg.adam+cfg.lbfgs,
                 parameters=sum(p.numel() for p in model.parameters()), step=0)

    def publish(phase):
        state.update(phase=phase, history=history.copy(), elapsed=round(time.monotonic()-start, 3))
        report(state.copy())

    def snapshot():
        state["metrics"] = evaluate(model, valid)
        state["saved_step"] = state["step"]
        blob = dict(config=config, step=state["step"], metrics=state["metrics"],
                    weights={k: v.detach().cpu() for k,v in model.state_dict().items()})
        tmp = directory/"weights.tmp"
        torch.save(blob, tmp)
        tmp.replace(directory/"weights.pt")

    for phase, count in [("Adam", cfg.adam), ("L-BFGS", cfg.lbfgs)]:
        if not count:
            continue
        if phase == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        else:
            optimizer = torch.optim.LBFGS(model.parameters(), lr=1., max_iter=1,
                                          history_size=20, line_search_fn="strong_wolfe")
        for i in range(count):
            if i == 0 or (phase == "Adam" and i % 10 == 0):
                batch = torch.rand(cfg.points, 4, generator=generator).to(device)

            def closure():
                if cancelled():
                    raise Stopped()
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, batch)
                if not torch.isfinite(loss).item():
                    raise ValueError("Loss diverged. Try a smaller problem or CPU.")
                loss.backward()
                return loss

            # Both optimizers return the objective before the update.
            loss = optimizer.step(closure)
            history.append(float(loss.detach()))
            state["step"] += 1
            if state["step"] % 100 == 0 or i == count-1:
                snapshot()
            if state["step"] % 5 == 0 or i == count-1 or i == 0:
                publish(phase)
    publish("complete")
    (directory/"result.tmp").write_text(json.dumps(state, allow_nan=False))
    (directory/"result.tmp").replace(directory/"result.json")
    return state


@torch.no_grad()
def section(model, time, z, n=41):
    v = torch.linspace(0, 1, n)
    yy, xx = torch.meshgrid(v, v, indexing="ij")
    xyz = torch.stack([xx, yy, torch.full_like(xx, z), torch.full_like(xx, time)], -1)
    x = xyz.reshape(-1, 4)
    return {"n": n, "predicted": model.physical(x).tolist(),
            "exact": reference(model.cfg, x).tolist()}
