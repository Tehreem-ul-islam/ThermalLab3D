"""TensorFlow training, evaluation and native Keras checkpoints."""
import json
import math
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize

from .models import PINN, devices, objective, reference, residual


class Stopped(Exception):
    pass


def restore(path):
    """Read a local Keras model without custom objects or executable Lambda layers."""
    with tf.device("/CPU:0"):
        return tf.keras.models.load_model(path, compile=False, safe_mode=True)


def rms(values):
    return tf.sqrt(tf.reduce_mean(tf.square(values), axis=0)).numpy().tolist()


def evaluate(model, samples):
    eq = rms(residual(model, samples))
    rmse = rms(model.physical(samples)-reference(model.cfg, samples))
    if not all(map(math.isfinite, eq+rmse)):
        raise ValueError("Non-finite result. Reduce the time horizon or source strength.")
    return {"rmse": rmse, "equation_rms": eq}


def train(cfg, directory, report=lambda state: None, cancelled=lambda: False):
    device = devices()[-1] if cfg.device == "auto" else cfg.device
    if device not in devices():
        raise ValueError(f"{device} unavailable")
    with tf.device(f"/{device.upper()}:0"):
        return _train(cfg, Path(directory), report, cancelled, device)


def _train(cfg, directory, report, cancelled, device):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    model = PINN(cfg)
    variables = model.trial.trainable_variables
    valid = tf.constant(rng.random((512, 4), dtype=np.float32))
    history = []
    start = time.monotonic()
    state = dict(config=cfg.model_dump(mode="json"), device=device,
                 tensorflow=tf.__version__, total=cfg.adam+cfg.lbfgs,
                 parameters=model.trial.count_params(), step=0)

    def publish(phase):
        state.update(phase=phase, history=history.copy(), elapsed=round(time.monotonic()-start, 3))
        report(state.copy())

    def snapshot():
        state["metrics"] = evaluate(model, valid)
        tmp = directory/"pending.keras"
        model.physical.save(tmp)
        tmp.replace(directory/"model.keras")
        state["saved_step"] = state["step"]

    def record(phase, loss):
        if not np.isfinite(loss):
            raise ValueError("Loss diverged. Reduce duration or source strength.")
        history.append(float(loss))
        state["step"] = len(history)
        if len(history) % 100 == 0:
            snapshot()
        if len(history) == 1 or len(history) % 5 == 0:
            publish(phase)

    @tf.function(autograph=False)
    def gradients(x):
        # This outer parameter tape differentiates through the two spatial tapes.
        with tf.GradientTape() as tape:
            loss = objective(model, x)
        return loss, tape.gradient(loss, variables)

    adam = tf.keras.optimizers.Adam(learning_rate=.003)
    adam.build(variables)

    @tf.function(autograph=False)
    def adam_update(x):
        loss, grads = gradients(x)
        adam.apply_gradients(zip(grads, variables))
        return loss

    publish("Adam")
    for i in range(cfg.adam):
        if cancelled():
            raise Stopped()
        if i % 10 == 0:
            batch = tf.constant(rng.random((cfg.points, 4), dtype=np.float32))
        record("Adam", adam_update(batch).numpy())
    if state.get("saved_step") != len(history):
        snapshot()
    publish("Adam")

    if cfg.lbfgs:
        # SciPy controls the line search. TensorFlow evaluates every loss and gradient.
        fixed = tf.constant(rng.random((cfg.points, 4), dtype=np.float32))
        sizes = [int(np.prod(v.shape)) for v in variables]
        offsets = np.cumsum([0, *sizes])

        def assign(vector):
            for v, a, b in zip(variables, offsets, offsets[1:]):
                v.assign(vector[a:b].reshape(v.shape).astype(np.float32))

        def value_grad(vector):
            if cancelled():
                raise Stopped()
            assign(vector)
            loss, grads = gradients(fixed)
            gradient = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)
            return float(loss.numpy()), gradient.numpy().astype(np.float64)

        def accepted(intermediate_result):
            # SciPy calls this only for accepted steps, not line-search probes.
            assign(intermediate_result.x)
            record("L-BFGS", intermediate_result.fun)

        publish("L-BFGS")
        initial = np.concatenate([v.numpy().ravel() for v in variables]).astype(np.float64)
        result = minimize(value_grad, initial, jac=True, method="L-BFGS-B",
                          callback=accepted, options={"maxiter": cfg.lbfgs, "maxcor": 20,
                                                      "ftol": 1e-12, "gtol": 1e-9, "maxls": 40})
        if result.status not in (0, 1):
            raise ValueError(f"L-BFGS failed: {result.message}")
        assign(result.x)
        state["optimizer_status"] = str(result.message)
        snapshot()
    if cancelled():
        raise Stopped()
    state.update(phase="complete", history=history.copy(), elapsed=round(time.monotonic()-start, 3))
    (directory/"result.tmp").write_text(json.dumps(state, allow_nan=False))
    (directory/"result.tmp").replace(directory/"result.json")
    report(state.copy())
    return state


def section(model, cfg, time, z, n=41):
    v = tf.linspace(0., 1., n)
    yy, xx = tf.meshgrid(v, v, indexing="ij")
    xyz = tf.stack([xx, yy, tf.fill([n, n], float(z)), tf.fill([n, n], float(time))], -1)
    x = tf.reshape(xyz, [-1, 4])
    return {"n": n, "predicted": model(x).numpy().tolist(),
            "exact": reference(cfg, x).numpy().tolist()}
