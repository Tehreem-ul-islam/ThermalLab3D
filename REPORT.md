# EigenFlux 3D PINN

**Physics-informed neural networks for heat conduction, channel flow and heat recovery**

## Abstract

This project investigates whether a compact physics-informed neural network can resolve the temperature and heat flux in a homogeneous rectangular block and recover its conductivity from sparse measurements. A spatial sine expansion reduces the field problem to time-dependent mode amplitudes. A single network learns a dimensionless response shared by all amplitudes. The browser implementation supports heating, cooling, point measurements, cross-sections and a whole-block energy audit. A benchmark compares three widths and two sampling strategies against exact and numerical references. A second study examines sensor position and noise. All reported measurements are simulated.

## Research questions

1. How do network width and residual-based refinement affect prediction error under a fixed optimizer budget?
2. Does the solution satisfy temperature constraints and conserve energy when reconstructed in three spatial dimensions?
3. How does sensor location influence conductivity recovery for a given noise amplitude?

## Physical model

The block occupies the Cartesian product of intervals from 0 to each length Lᵢ. Time starts at zero. Assume constant isotropic conductivity k, density ρ and specific heat cₚ. Heat flows down the temperature gradient. Conservation of energy gives

```
q = −k ∇T                                         [W/m²]
ρ cₚ ∂T/∂t = −∇·q + Q = k ∇²T + Q                 [W/m³]
T on all six faces = Tw
T(x,y,z,0) = Tw + A sin(πx/Lx) sin(πy/Ly) sin(πz/Lz)
```

For each coordinate let θᵢ = πxᵢ/Lᵢ. The steady source is Q₀ times the product of three copies of a profile g evaluated at the corresponding angles.

| Profile | g(θ) | Sine expansion |
|---|---|---|
| Distributed | sin θ | sin θ |
| Off-centre | sin θ (1 + 0.8 cos θ) | sin θ + 0.4 sin 2θ |
| Focused | sin³ θ | 0.75 sin θ − 0.25 sin 3θ |

Q₀ is a scale in W/m³. The off-centre peak can exceed it. The initial rise A is the centre temperature above the walls at time zero. Temperature differences in °C and K have the same numerical value.

## Model construction

Write T − Tw as a sum of aₘ(t) φₘ, where φₘ is the product of three sines with wave numbers bᵢ = mᵢπ/Lᵢ. Every basis function vanishes at every face and satisfies ∇²φₘ = −|b|² φₘ. The specified profiles require at most eight spatial modes. The expansion represents these inputs exactly.

```
λₘ = k |b|² / (ρ cₚ)
aₘ′ + λₘ aₘ = Qₘ / (ρ cₚ)
Sₘ = Qₘ / (ρ cₚ λₘ)
aₘ(t) = Sₘ + (aₘ(0) − Sₘ) f(λₘ t)
```

Substitution gives the same dimensionless initial-value problem for every mode. With s = λₘt it is f′ + f = 0, f(0) = 1. Training uses this equation alone. The exact reference uses exp(−s). For the neural response define u = s/(1+s), v = 1/(1+s).

```
h(u) = 1 + Σⱼ wⱼ [tanh(aⱼu + bⱼ) − tanh(bⱼ)]
f(s) = v h(u)
r(s) = f′(s) + f(s) = v u h(u) + v³ h′(u)
loss = mean(r²)
```

This construction fixes the initial value and forces the response toward zero at long times. Spatial differentiation gives all three flux components. The plotted physical residual in K/s sums λₘ(aₘ(0) − Sₘ)r(λₘt)φₘ. This differs from the dimensionless training residual.

The network learns a scalar time response. The complete predictor accepts x, y, z and t through the spatial reconstruction and time scaling. This reduction exploits known separability and limits the geometry and boundary conditions it can handle. For this special problem direct exponential evaluation is simpler. The research focus is the effect of physics-informed training and its error on downstream estimates.

## Training and evaluation protocol

Each hidden unit has three trainable parameters. Deterministic initial slopes and offsets span the transformed domain, and output weights start at zero. The optimizer solves a damped Gauss–Newton system by Cholesky factorization using analytic derivatives. Accepted steps lower damping and rejected steps raise it. The implementation counts 120 attempted steps. Initial training uses 96 equally spaced values of u in [0,1). After 55 steps, 32 points are added either across the domain or at the highest absolute residuals among 511 candidates. This is a single refinement round. Evaluation uses 500 separate midpoint samples in u.

The independent finite-difference implementation evaluates the source directly on a Cartesian grid. It advances the seven-point Laplacian with forward Euler. The step count keeps α Δt Σᵢ 1/Δxᵢ² ≤ 0.45, with α = k/(ρ cₚ). Runs above 60 million estimated cell updates are skipped in the interface. The PINN and exact reference remain available. Temperature RMSE averages squared differences over interior nodes before taking the square root. Vector flux RMSE uses the squared norm of the vector error.

For the energy audit, integrate each mode over the volume using the product of (1 − cos(bᵢ Lᵢ))/bᵢ. Stored energy above Tw is ρcₚ times integrated excess temperature. Outward power integrates the signed normal Fourier flux across opposite faces. The diagnostic dE/dt + Pout − Pin should approach zero. Analytic differentiation and integration share the modal representation, so the audit complements the independent finite-difference comparison.

## Results

Default dimensions are 120 × 90 × 80 mm, k = 45 W/(m·K), ρ = 7850 kg/m³, cₚ = 470 J/(kg·K), Tw = 20 °C, A = 60 K and Q₀ = 4 MW/m³. With off-centre heating at 27 s, the model gives about 891.69 W generated, 1271.82 W leaving and −380.14 W stored per second. The balance error is about −0.0082 W. The negative storage rate means that the solid cools overall despite internal heating.

### Endpoint validation

The default 16-unit adaptive model at 60 seconds gives the following results. Errors are relative to the analytical field.

| Intervals per axis | Interior nodes | PINN RMSE (K) | FD RMSE (K) | PINN flux RMSE (W/m²) |
|---:|---:|---:|---:|---:|
| 8 | 343 | 0.0000716 | 0.176 | 0.202 |
| 12 | 1,331 | 0.0000667 | 0.0719 | 0.198 |
| 20 | 6,859 | 0.0000633 | 0.0244 | 0.195 |

Finite-difference error decreases with refinement. Changing this evaluation grid leaves the trained network unchanged. The neural model has exact spatial modes for these inputs, which gives it a substantial advantage over coarse finite differences. These values do not establish general superiority or comparable runtime.

### Width and sampling

Each row averages nine RMSE values from three profiles at 5, 30 and 60 seconds on the 12-interval grid. The 54 rows in benchmark.csv use six trained networks, each reused for nine evaluations.

| Units | Uniform mean RMSE (K) | Adaptive mean RMSE (K) |
|---:|---:|---:|
| 8 | 0.00025686 | 0.00034074 |
| 16 | 0.00004394 | 0.00003408 |
| 24 | 0.00015836 | 0.00022684 |

The middle width performed best. Refinement helped only at 16 units. Emphasizing large local residuals changes the distribution of training effort. This single deterministic initialization cannot establish the cause of the differences. Repeated initializations and matched wall-clock budgets would strengthen a comparison.

### Inverse problem

Minimize the mean square difference between readings and PINN temperatures at one location over 0.1–500 W/(m·K). An 81-point logarithmic scan selects a bracket, then 60 ternary search iterations refine it. All other parameters remain fixed. The estimate depends on those assumptions and the local shape of the objective.

The study uses 15 samples spaced four seconds apart. Synthetic readings come from the exact solution plus δ sin(13.7 i), starting at i = 0. A location fraction of 0.4 means (0.4Lx, 0.4Ly, 0.4Lz). Entries below are absolute relative conductivity errors in percent.

| Location fraction | δ = 0.05 K | δ = 0.5 K | δ = 1 K |
|---:|---:|---:|---:|
| 0.10 | 0.179 | 1.771 | 3.500 |
| 0.25 | 0.018 | 0.188 | 0.375 |
| 0.40 | 0.011 | 0.112 | 0.225 |
| 0.50 | 0.013 | 0.127 | 0.254 |

The near-wall sensor is less informative in this setup because temperatures approach a fixed boundary value. At 40% and δ = 0.05 K the estimated conductivity is 44.995 W/(m·K). These deterministic disturbances illustrate sensitivity. They provide no statistical confidence interval.

## Limitations and experimental extension

The method excludes arbitrary meshes, interfaces, convection, radiation, phase changes and temperature-dependent properties. Preset constants are examples. Extreme parameter combinations can produce physically implausible temperatures. Check the balance, reference errors and material assumptions for every setup. This software has no physical instrumentation or experimental validation.

A physical follow-up would record independently calibrated interior and wall measurements, document uncertainties in geometry and source power, and verify the assumed initial and boundary profiles before fitting. Fit one sensor and reserve separate positions and times for validation. Report discrepancies and quantify sensitivity to uncertain inputs. If the measured boundaries vary significantly, change the boundary model before interpreting the recovered k.

## Background reading

- Raissi, Perdikaris and Karniadakis, [Physics Informed Deep Learning, Part I](https://arxiv.org/abs/1711.10561), on training with differential equation constraints.
- Wu et al., [A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks](https://arxiv.org/abs/2207.10289), on the effect of residual point selection.

The numerical tables above come from this project's scripts.

## Extension 1 — Forced convection in a rectangular duct

### Research objective

Quantify the trade-off between heat removal and pumping power. Investigate how mesh resolution affects pressure loss and outlet temperature. A second objective is to estimate how much heat a downstream exchanger can recover from the fluid.

### Momentum model

Use steady, incompressible, Newtonian, fully developed laminar flow in a straight rectangular duct of width W, height H and length L. The inlet velocity profile is already developed. Transverse velocity is zero. With G = −dp/dx, the axial velocity u satisfies

```
−μ (u_yy + u_zz) = G
u = 0 on the duct perimeter
u = (G H² / μ) φ
−H² (φ_yy + φ_zz) = 1
```

For centred transverse coordinates Y and Z scaled to [−1,1], the trial field is

```
φ = (1−Y²)(1−Z²) Σⱼ wⱼ tanh(aⱼY² + bⱼZ² + cⱼ)
```

The factors impose no slip. Squared arguments impose reflection symmetry. The network uses 65 fixed nonlinear features and trains the output weights by regularized linear least squares on the analytic momentum residual at 28 × 28 points in one quadrant. A separate 21 × 21 grid measures residual RMS. This is a physics-informed extreme learning machine. It uses a different training strategy from the transient solid PINN. Scale the velocity by its cell average to enforce the requested mean speed V.

```
Δp = μ L V / (H² mean(φ))
Dh = 2WH / (W+H)
Re = ρ V Dh / μ                  Pr = μ cₚ / k
Pe = Re Pr                       hydraulic power = Δp V W H
Darcy friction factor = 2 Δp Dh / (ρ V² L)
```

As an independent check, let a = max(W,H), b = min(W,H). The rectangular-duct series gives the mobility μV/G as

```
b²/12 [1 − 192 b/(π⁵ a) Σ tanh(mπa/(2b))/m⁵]
```

The sum uses positive odd m through 159. Pressure error includes spatial quadrature and network approximation. The laminar cutoff of 2,000 is a software domain restriction. Actual transition depends on inlet disturbances and geometry.

### Fluid energy model

With constant properties, negligible viscous heating and no axial conduction, the steady field satisfies

```
ρ cₚ u ∂T/∂x = k (T_yy + T_zz)
T(0,y,z) = Tin
```

A cell-centred finite-volume discretization uses backward Euler marching in x. Each interior face contributes k Aface / Δnormal. A jacket boundary contributes conductance Aface divided by the sum of the half-cell fluid resistance, wall thickness / wall conductivity and 1/h. The alternative heater applies uniform power over the bottom wall and insulates the other walls. A symmetric banded Cholesky factorization is reused along the channel. The heat equation here is numerical. The neural network supplies the velocity field.

Bulk temperature is weighted by mass flow. The audit compares accumulated boundary heat with mass flow × cₚ × (Tout − Tin). A small mismatch demonstrates discrete conservation. It cannot by itself establish spatial accuracy. The energy solve is appropriate when axial advection dominates axial diffusion. The interface warns about low Pe, large temperature excursions and possible water phase changes. No property or phase corrections are applied.

### Grid sensitivity and cooling design

The jacket benchmark uses water at 0.08 m/s, a 600 × 12 × 8 mm duct, inlet 20 °C, jacket 65 °C, external h of 850 W/(m²·K) and a 1 mm wall with conductivity 16 W/(m·K).

| Axial × transverse cells | Outlet °C | Pressure loss Pa | Pressure error | Heat W |
|---|---:|---:|---:|---:|
| 48 × 12² | 28.193 | 13.524 | 0.843% | 262.24 |
| 80 × 20² | 28.103 | 13.598 | 0.303% | 259.36 |
| 128 × 32² | 28.073 | 13.623 | 0.117% | 258.39 |

The series pressure loss is 13.639 Pa. The last outlet change is 0.030 K. The velocity network is fixed during this refinement. Temperature and pressure still include network error. The speed sweep uses the coarsest mesh. For maximum outlet 30 °C and maximum drop 100 Pa, the lowest-power feasible sample is 0.068 m/s at 0.075 mW hydraulic power. The discrete sweep can miss a better intermediate speed. Pump efficiency and losses in fittings and manifolds are excluded.

The channel-study.csv experiment spans four illustrative fluids, two thermal boundaries and three meshes. Air uses 1.5 m/s and 0.2 W in heater mode. Liquids use 0.08 m/s and 10 W. These are different operating points and cannot support a controlled ranking of fluids. A follow-up comparison could hold pumping power and heat input fixed.

### Connection to the transient solid

The handoff freezes the solid's integrated outward power at the selected time and divides it equally among parallel ducts. In heater mode, the bank's outlet obeys

```
Tout = Tin + Psolid / (Nducts ρ V W H cₚ)
```

At the default 27 s instant, 1,271.82 W distributed across 16 channels raises water from 20 °C to 22.484 °C. This idealized calculation assumes complete heat capture and identical flow division. The original solid retains fixed boundary temperatures. No fluid temperature feeds back into the solid. A fully coupled transient model would enforce matching temperature and normal heat flux at a shared interface and resolve the actual contact area.

## Extension 2 — Heat exchanger sizing and heat recovery

The combined channel outlet feeds a separate ideal two-stream exchanger with constant overall transfer coefficient U and negligible ambient losses. Let Ch and Cc be the hot and cold heat capacity rates, Cmin the smaller, r = Cmin/Cmax, and NTU = UA/Cmin. Integrating the stream energy equations along the heat transfer area gives

```
Parallel effectiveness = (1 − exp(−NTU(1+r))) / (1+r)
Counterflow effectiveness = (1 − exp(−NTU(1−r))) / (1 − r exp(−NTU(1−r)))
Counterflow at r = 1 gives NTU/(1+NTU)
Q = effectiveness × Cmin × (Th,in − Tc,in)
Th,out = Th,in − Q/Ch            Tc,out = Tc,in + Q/Cc
```

The sizing calculation inverts effectiveness for the requested hot outlet. At or above the infinite-area effectiveness, the target is unreachable with finite area. The chart's horizontal axis is fraction of area measured from the hot inlet. For counterflow, the cold inlet appears at the right.

Using the standard duct mesh, cold inlet 10 °C, cold mass flow 0.015 kg/s, cold specific heat 4,180 J/(kg·K), U = 450 W/(m²·K) and A = 0.09 m² gives the following results.

| Arrangement | Hot outlet °C | Cold outlet °C | Duty W | Area for 16 °C hot outlet |
|---|---:|---:|---:|---:|
| Counterflow | 16.577 | 15.884 | 368.91 | 0.0998 m² |
| Parallel | 17.891 | 15.213 | 326.87 | Unreachable |

Recovered heat can exceed jacket heat because the downstream exchanger also cools the stream below its original 20 °C inlet. Its cold supply enters at 10 °C. The exchanger-study.csv file compares six areas in each arrangement. This ideal model omits fouling dynamics, pressure losses in the exchanger and detailed plate geometry. All fluid results are simulations.

## Direct space-time PINNs in TensorFlow and Keras

The Deep PINN tab adds two independent experiments. Both take normalized space-time coordinates (X, Y, Z, τ) in the unit hypercube. A multilayer tanh network and differentiable trial functions let TensorFlow compute derivatives in all four coordinates. The original JavaScript calculations remain available for comparison. The measurements earlier in this report refer to those original methods.

### Transient heat equation

Let S = max(1 K, initial rise A, duration D times source scale Q₀ divided by ρcₚ). Predict normalized excess temperature θ = (T − Tw)/S. Each normalized coordinate maps to the corresponding physical axis length Lᵢ. Let B be the product of sin(πXᵢ). The network represents a correction with explicit position and time dependence.

```
θ = B [A/S + τ N(cos(πX), cos(πY), cos(πZ), 2τ−1)]
r = θ_τ − D/(ρcₚ) [k Σᵢ θ_XᵢXᵢ / Lᵢ² + Q/S]
loss = mean(r²)
```

The sine product and time factor enforce the prescribed six walls and initial field. The network learns the full transient correction. The training residual contains no exact modal amplitudes. Sine, off-centre and focused heating use the original source profiles. After training the evaluation code uses the exact finite sine expansion to compute temperature error in kelvins. Strongly disparate scales, long durations and narrow thermal layers may require more samples or a different normalization.

### Incompressible 3D Navier–Stokes benchmark

An unforced dimensionless fluid occupies a periodic cube with edge 2π over 0 ≤ t ≤ 1. Density is one. Each coordinate uses sine and cosine features for periodicity. Position derivatives include the 1/(2π) change of variables. Three velocity outputs and one pressure output start at the ABC vortex initial field and add t times four network corrections.

```
u₀ = (sin z + cos y, sin x + cos z, sin y + cos x)
p₀ = (3 − |u₀|²)/2
rᵢ = ∂uᵢ/∂t + u · ∇uᵢ + ∂p/∂xᵢ − ν∇²uᵢ
rdiv = ∇ · u
loss = mean over points and the four residuals of r² + mean(p(0,0,0,t)²)
```

The pressure condition fixes a time-dependent additive constant. The manufactured benchmark is an exact unforced solution. Its velocity has curl equal to itself and Laplacian equal to its negative, so the nonlinear term becomes the gradient of kinetic energy and cancels the pressure gradient. For validation use u = u₀ exp(−νt) and p = p₀ exp(−2νt). Only the initial fields enter the trial function. The network receives no later solution labels. Momentum and divergence are enforced softly, so finite training leaves residuals. This experiment concerns periodic vortex decay, separate from fully developed flow with solid duct walls.

### Optimization and validation

Both examples use three hidden layers of width 32, 1,024 collocation points per batch, seed 42, 800 Keras Adam steps at 0.003 and up to 150 L-BFGS iterations. Each hidden unit uses tanh activation. TensorFlow uses two nested GradientTape contexts to calculate first derivatives and diagonal spatial second derivatives. A third tape computes the gradient of the complete residual loss with respect to the Keras parameters. Training graphs use tf.function.

Adam draws fresh random space-time points every ten steps. The SciPy L-BFGS-B implementation runs without parameter bounds, with history size 20. It uses the same TensorFlow loss and gradients on one fixed batch. The line search may evaluate several candidates per accepted iteration. The loss chart records pre-update values for Adam and accepted objective values for L-BFGS.

Each run stores a standalone Keras inference model and a JSON summary. The error metrics use 512 independent points drawn once and kept fixed for that run. Training excludes analytical target values. Temperature RMSE uses kelvins. Flow RMSE and all residuals are dimensionless. Training times and outputs can vary by hardware and package version. These example runs demonstrate the pipeline and do not establish physical accuracy.

### Measured TensorFlow examples

The bundled checkpoints were trained on CPU using Python 3.12 and TensorFlow 2.21.0. The heat example uses the default steel block and off-centre heating. The periodic vortex uses ν = 0.1.

| Model | Parameters | Steps | Held-out RMSE |
|---|---:|---:|---|
| Temperature | 2,305 | 950 | 0.020907 K |
| Vortex (u, v, w, p) | 2,500 | 950 | 0.0029489, 0.002367, 0.0026012, 0.013013 |

The normalized heat residual RMS was 0.0046744. Flow residuals for x, y, z momentum and divergence respectively were 0.0082968, 0.007483, 0.0077891, 0.0043151. Incompressibility is approximate. The temperature metric spans the whole time interval. The modal solver's earlier table measures one endpoint on a spatial grid, so those errors cannot be compared directly. The bundled examples use a larger training budget than the quick settings initially shown in the form.
