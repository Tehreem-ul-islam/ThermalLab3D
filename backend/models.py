"""Direct space-time PINNs. All four network inputs are normalized to [0,1]."""
import math
from typing import Annotated, Literal

import tensorflow as tf
from pydantic import BaseModel, ConfigDict, Field
from tensorflow import keras
from tensorflow.keras import ops

PI = math.pi
Length = Annotated[float, Field(ge=0.0005, le=1.0)]


class Solid(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    L: tuple[Length, Length, Length] = (.12, .09, .08)
    k: float = Field(45, ge=.1, le=500)
    rho: float = Field(7850, ge=100, le=25000)
    cp: float = Field(470, ge=100, le=6000)
    wall: float = Field(20, ge=-100, le=1000)
    rise: float = Field(60, ge=0, le=1000)
    power: float = Field(4e6, ge=0, le=1e8)
    shape: Literal["offset", "sine", "focus"] = "offset"
    duration: float = Field(60, ge=.01, le=86400)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    problem: Literal["heat", "flow"] = "heat"
    solid: Solid = Field(default_factory=Solid)
    viscosity: float = Field(.1, ge=.001, le=1)
    width: int = Field(32, ge=8, le=128)
    depth: int = Field(3, ge=2, le=6)
    points: int = Field(256, ge=32, le=4096)
    adam: int = Field(200, ge=1, le=5000)
    lbfgs: int = Field(30, ge=0, le=300)
    seed: int = Field(42, ge=0, le=2147483647)
    device: Literal["auto", "cpu", "gpu"] = "auto"


def devices():
    return ["cpu", "gpu"] if tf.config.list_physical_devices("GPU") else ["cpu"]


def xyz_product(a):
    return a[:, :1] * a[:, 1:2] * a[:, 2:3]


def abc(a):
    """Initial velocity and gauge-fixed pressure of the periodic ABC vortex."""
    x, y, z = ops.split(a, 3, axis=1)
    velocity = ops.concatenate([ops.sin(z)+ops.cos(y), ops.sin(x)+ops.cos(z),
                                ops.sin(y)+ops.cos(x)], axis=1)
    pressure = (3 - ops.sum(ops.square(velocity), axis=1, keepdims=True)) / 2
    return ops.concatenate([velocity, pressure], axis=1)


class PINN:
    """Keras Functional models that share weights for training and inference."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.heat = cfg.problem == "heat"
        s = cfg.solid
        self.scale = max(s.rise, s.duration*s.power/(s.rho*s.cp), 1.)
        inputs = keras.Input(shape=(4,), name="normalized_xyzt")
        t = inputs[:, 3:]
        angle = inputs[:, :3]*(PI if self.heat else 2*PI)
        features = [ops.cos(angle), 2*t-1]
        if not self.heat:
            features.insert(0, ops.sin(angle))
        h = ops.concatenate(features, axis=1)
        for i in range(cfg.depth):
            h = keras.layers.Dense(cfg.width, activation="tanh",
                kernel_initializer=keras.initializers.GlorotUniform(seed=cfg.seed+i))(h)
        delta = keras.layers.Dense(1 if self.heat else 4,
            kernel_initializer=keras.initializers.GlorotUniform(seed=cfg.seed+cfg.depth))(h)
        if self.heat:
            y = xyz_product(ops.sin(angle))*(t*delta + s.rise/self.scale)
            physical = y*self.scale + s.wall
        else:
            y = physical = abc(angle) + t*delta
        self.trial = keras.Model(inputs, y, name="trial")
        # Include preprocessing and physical units in the standalone .keras file.
        self.physical = keras.Model(inputs, physical, name="eigenflux_"+cfg.problem)

    def __call__(self, x):
        return self.trial(x)


def residual(model, x):
    """Differentiate independent rows of the batch using nested gradient tapes."""
    x = tf.convert_to_tensor(x)
    with tf.GradientTape(persistent=True, watch_accessed_variables=False) as outer:
        outer.watch(x)
        with tf.GradientTape(persistent=True, watch_accessed_variables=False) as inner:
            inner.watch(x)
            y = model(x)
            fields = tf.unstack(y, axis=1)
        gradients = [inner.gradient(field, x) for field in fields]
        spatial = [tf.unstack(g, axis=1)[:3] for g in gradients[:3]]
    del inner
    # Take only the diagonal spatial second derivatives.
    second = [[outer.gradient(d, x)[:, j] for j, d in enumerate(row)] for row in spatial]
    del outer
    if model.heat:
        s = model.cfg.solid
        lap = tf.add_n([d/L**2 for d, L in zip(second[0], s.L)])
        angle = x[:, :3]*PI
        profile = tf.sin(angle)
        if s.shape == "focus":
            profile = profile**3
        elif s.shape == "offset":
            profile *= 1+.8*tf.cos(angle)
        src = s.power*xyz_product(profile)[:, 0]/model.scale
        return (gradients[0][:, 3] - s.duration*(s.k*lap+src)/(s.rho*s.cp))[:, None]

    grad_p = gradients[3][:, :3]/(2*PI)
    equations = []
    for i, grad in enumerate(gradients[:3]):
        advect = tf.reduce_sum(y[:, :3]*grad[:, :3], axis=1)/(2*PI)
        lap = tf.add_n(second[i])/(2*PI)**2
        equations.append(grad[:, 3]+advect+grad_p[:, i]-model.cfg.viscosity*lap)
    div = tf.add_n([spatial[i][i] for i in range(3)])/(2*PI)
    return tf.stack([*equations, div], axis=1)


def objective(model, x):
    loss = tf.reduce_mean(tf.square(residual(model, x)))
    if not model.heat:
        origin = tf.concat((tf.zeros_like(x[:, :3]), x[:, 3:]), axis=1)
        loss += tf.reduce_mean(tf.square(model(origin)[:, 3]))
    return loss


def reference(cfg, x):
    """Exact solutions for evaluation only."""
    x = tf.convert_to_tensor(x)
    if cfg.problem == "flow":
        init = abc(x[:, :3]*(2*PI))
        decay = tf.exp(-cfg.viscosity*x[:, 3:])
        return tf.concat((init[:, :3]*decay, init[:, 3:]*decay**2), axis=1)
    s = cfg.solid
    basis = {"sine": [(1, 1.)], "focus": [(1, .75), (3, -.25)],
             "offset": [(1, 1.), (2, .4)]}[s.shape]
    result = tf.ones_like(x[:, 3:])*s.wall
    for i, a in basis:
        for j, b in basis:
            for k, c in basis:
                modes = tf.constant([i, j, k], dtype=x.dtype)
                rate = s.k*PI**2*sum((m/L)**2 for m, L in zip((i,j,k), s.L))/(s.rho*s.cp)
                peak = s.rise if i+j+k == 3 else 0.
                steady = s.power*a*b*c/(s.rho*s.cp*rate)
                amp = peak - (steady-peak)*tf.math.expm1(-rate*s.duration*x[:, 3:])
                result += amp*xyz_product(tf.sin(x[:, :3]*PI*modes))
    return result
