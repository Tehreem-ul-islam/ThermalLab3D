"""Direct space-time PINNs. All four network inputs are normalized to [0,1]."""
import math
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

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
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"


def devices():
    available = ["cpu"]
    if torch.cuda.is_available():
        available.append("cuda")
    if torch.backends.mps.is_available():
        available.append("mps")
    return available


def xyz_product(a):
    # Explicit product supports second derivatives at zero and on Metal.
    return a[:, :1] * a[:, 1:2] * a[:, 2:3]


def abc(a):
    x, y, z = a.unbind(1)
    velocity = torch.stack((z.sin()+y.cos(), x.sin()+z.cos(), y.sin()+x.cos()), 1)
    pressure = (3 - velocity.square().sum(1, keepdim=True)) / 2
    return torch.cat((velocity, pressure), 1)


class PINN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        s = cfg.solid
        self.scale = max(s.rise, s.duration*s.power/(s.rho*s.cp), 1.)
        self.heat = cfg.problem == "heat"
        dim = 4 if self.heat else 7
        layers = []
        for _ in range(cfg.depth):
            layers.extend([nn.Linear(dim, cfg.width), nn.Tanh()])
            dim = cfg.width
        layers.append(nn.Linear(dim, 1 if self.heat else 4))
        self.net = nn.Sequential(*layers)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        t = x[:, 3:]
        if self.heat:
            angle = x[:, :3]*PI
            # Hard initial and wall constraints. No temporal decay law supplied.
            h = self.net(torch.cat((angle.cos(), 2*t-1), 1))
            return xyz_product(angle.sin())*(self.cfg.solid.rise/self.scale + t*h)
        a = x[:, :3]*(2*PI)
        features = torch.cat((a.sin(), a.cos(), 2*t-1), 1)
        return abc(a) + t*self.net(features)

    def physical(self, x):
        y = self(x)
        return self.cfg.solid.wall + self.scale*y if self.heat else y


def derivative(y, x):
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]


def residual(model, x):
    """Dimensionless heat residual or three momentum equations and divergence."""
    x = x.detach().requires_grad_(True)
    y = model(x)
    s = model.cfg.solid
    if model.heat:
        dy = derivative(y, x)
        lap = sum(derivative(dy[:, i], x)[:, i]/s.L[i]**2 for i in range(3))
        a = x[:, :3]*PI
        profile = a.sin()
        if s.shape == "focus":
            profile = profile**3
        elif s.shape == "offset":
            profile = profile*(1+.8*a.cos())
        src = s.power*xyz_product(profile).flatten()/model.scale
        return (dy[:, 3] - s.duration*(s.k*lap+src)/(s.rho*s.cp))[:, None]

    grad_p = derivative(y[:, 3], x)[:, :3]/(2*PI)
    eqs, div = [], 0.
    for i in range(3):
        d = derivative(y[:, i], x)
        div = div + d[:, i]/(2*PI)
        advect = (y[:, :3]*d[:, :3]).sum(1)/(2*PI)
        lap = sum(derivative(d[:, j], x)[:, j] for j in range(3))/(2*PI)**2
        eqs.append(d[:, 3]+advect+grad_p[:, i]-model.cfg.viscosity*lap)
    return torch.stack([*eqs, div], 1)


def objective(model, x):
    loss = residual(model, x).square().mean()
    if not model.heat:
        # Pressure is defined only up to a time-dependent constant.
        origin = torch.cat((torch.zeros_like(x[:, :3]), x[:, 3:]), 1)
        loss = loss + model(origin)[:, 3].square().mean()
    return loss


def reference(cfg, x):
    """Analytical fields used for reporting only, never for the training loss."""
    if cfg.problem == "flow":
        init = abc(x[:, :3]*(2*PI))
        decay = (-cfg.viscosity*x[:, 3:]).exp()
        return torch.cat((init[:, :3]*decay, init[:, 3:]*decay**2), 1)
    s = cfg.solid
    basis = {"sine": [(1, 1.)], "focus": [(1, .75), (3, -.25)],
             "offset": [(1, 1.), (2, .4)]}[s.shape]
    result = torch.full_like(x[:, 3:], s.wall)
    for i, a in basis:
        for j, b in basis:
            for k, c in basis:
                modes = x.new_tensor([i, j, k])
                rate = s.k*PI**2*sum((m/L)**2 for m, L in zip((i,j,k), s.L))/(s.rho*s.cp)
                peak = s.rise if i+j+k == 3 else 0.
                steady = s.power*a*b*c/(s.rho*s.cp*rate)
                amp = peak + (steady-peak)*(-torch.expm1(-rate*s.duration*x[:, 3:]))
                result += amp*xyz_product((x[:, :3]*PI*modes).sin())
    return result
