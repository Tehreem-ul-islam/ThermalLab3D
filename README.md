# EigenFlux 3D PINN

**Physics-informed simulation of heat transfer and fluid flow**

How much heat leaves a solid, how much water flow is needed to carry it away, and how much energy can a heat exchanger recover? EigenFlux connects those questions in a browser simulator. An optional TensorFlow/Keras and FastAPI service trains deep networks on the transient heat equation and incompressible Navier–Stokes equations.

![Channel flow showing the temperature field in a heated water duct](docs/channel.png)

| Experiment | Method | What to inspect |
|---|---|---|
| Deep PINN | TensorFlow GradientTape, Keras Adam and SciPy L-BFGS | Predicted and exact temperature, velocity and pressure fields |
| Transient solid | Modal physics-informed neural network (PINN) | Temperature, heat flux and power balance |
| Inverse conduction | Bounded least squares | Conductivity from a sensor time series |
| Channel flow | Physics-informed velocity network and finite-volume energy solver | Pressure drop, temperature and pumping power |
| Heat recovery | Effectiveness–NTU method | Counterflow and parallel-flow sizing |

**[Research report](REPORT.md)** · [Solid benchmarks](benchmark.csv) · [Sensor study](inverse-study.csv) · [Channel study](channel-study.csv) · [Exchanger study](exchanger-study.csv)

## Train a deep PINN with TensorFlow

The Deep PINN workspace uses TensorFlow 2 and Keras 3. The model learns from differential equation residuals computed with nested gradient tapes. Select one of two ready-to-use checkpoints, [heat](examples/heat/model.keras) or [periodic flow](examples/flow/model.keras), or train on your own settings.

![Neural prediction, analytical reference and error](docs/deep.png)

Use Python 3.12 in the extracted repository. On macOS or Linux, run `bash start.command` or use these commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell for the first two steps. Open [Deep PINN](http://127.0.0.1:8000/#deep) after startup. Use one Uvicorn worker. Stop with Ctrl+C.

1. Select a saved CPU example in the run menu. Compare the predicted XY section against the exact solution. Move the time and depth sliders. The two fields share a colour scale. The error panel has its own range.
2. To train, select a problem on the left. Heat uses the last **Train & simulate** settings from Simulator. The flow example is a separate periodic incompressible vortex with adjustable viscosity. It does not change the rectangular duct calculation under Fluids.
3. Set hidden layers, layer width, collocation points per batch, seed, optimizer steps and device. Auto prefers an available accelerator. Select CPU if your hardware lacks higher-order gradient support. GPU is available only when TensorFlow detects a GPU. Check the devices shown on the right. A compatible accelerator runtime and driver are required. The standard macOS setup can use CPU.
4. Press **Train network**. The chart shows Adam losses before each update and the losses of accepted L-BFGS steps. The latter optimizer may converge before the step limit. The summary and comparison maps use the latest saved checkpoint. **Stop training** cancels the active run. The last saved weights remain available during that session.
5. **Download Keras model** saves a portable .keras file containing the architecture and trained weights. Coordinate features, hard constraints and output scaling are included. **Export run** saves JSON with settings, loss history and metrics. Completed runs persist in `runs/<id>/` on the server. Keep this directory private and back it up separately. The checkpoints support inference. Export the JSON separately to preserve experiment settings and metrics. Earlier checkpoints from other frameworks cannot be loaded as Keras models.

The local service runs one training job at a time. Only start it on loopback. It has no user accounts or cloud storage. Training requires the Python server. A static site or the standalone HTML can still run the original four labs.

### Python API and reproduction

Open [interactive API documentation](http://127.0.0.1:8000/docs) with the service running. POST a JSON configuration to `/api/runs`, then poll `/api/runs/{id}`. For example, use `{"problem":"flow","device":"cpu","adam":200,"lbfgs":30}`. GET `/api/runs/{id}/section?time=1&z=0.5` for a 41 × 41 grid in increasing y then x order. Time and depth use fractions from 0 to 1. The final axis contains temperature in °C or dimensionless u, v, w and p. GET `/api/runs/{id}/weights` to download the checkpoint.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q backend
python -m backend.benchmark
```

The benchmark regenerates both CPU examples in `examples/`. Rebuild the portable HTML with `node build.js` after changing the web source. To evaluate a trusted checkpoint from the project root, supply rows of normalized x, y, z and time.

```python
import tensorflow as tf

model = tf.keras.models.load_model("examples/heat/model.keras", compile=False)
xyzt = tf.constant([[0.4, 0.4, 0.4, 0.45]], dtype=tf.float32)
print(model(xyzt).numpy())  # temperature in °C at 48, 36, 32 mm and 27 s
flow = tf.keras.models.load_model("examples/flow/model.keras", compile=False)
print(flow(xyzt).numpy())   # dimensionless u, v, w, pressure
```

For heat, normalize coordinates by the block lengths and time by the simulated duration. For flow, divide each spatial coordinate by 2π and use time in [0, 1]. No custom layer registration or project imports are required to evaluate the models. Only load trusted model files.

- `backend/models.py` defines the Keras networks, analytical references and derivative tapes.
- `backend/train.py` handles training, independent evaluation, checkpoints and inference.
- `backend/api.py` serves the application, runs and checkpoint downloads.
- `deep.js` handles device selection, monitoring and field comparisons.

## Run the offline simulator

Download the repository as a ZIP, extract it and open **EigenFlux-3D-PINN.html**. Alternatively, use the source files as described below.

Open **index.html** in a current desktop browser. The simulator trains on launch. It works offline with no server, Python installation or package downloads. Keep the HTML, CSS and six browser scripts together. The separate EigenFlux-3D-PINN.html build combines these files for sharing.

## Demonstration

![Solid thermal field with probe and cross-section](docs/solid.png)


1. Start with the steel block. The probe is 40% along each dimension. At 27 seconds the temperature is about 60.51 °C. Drag the block to adjust the viewing angle within the exposed octant.
2. Switch among XY, XZ and YZ. Click the section to set two probe coordinates and use the remaining slider to vary depth. Play the timeline. The colour scale updates with each frame using an 11³ sample grid. Field values beyond sampled extrema saturate. Arrows represent projected direction only. Use the numerical readouts for magnitudes.
3. Select heat flux and inspect its signed components. Compare total outward power with the rate of change of stored energy and power generated inside the block.
4. Open **Validation**. Compare the final time with the current probe time. The endpoint table always uses the full configured duration. Switch sampling or width and press **Train & simulate** to rerun. Modified settings take effect only on training. Reset restores setup defaults.
5. Return the probe to 40% on each axis. Open **Inverse lab**. Generate synthetic observations and estimate conductivity. Repeat near a wall. For experimental input, paste one time in seconds and one temperature in °C per line, separated by a comma, without a header. Times are relative to the initial state. Verify the geometry, probe, wall temperature, source and thermal properties before fitting.
6. **Export run** downloads SI settings, weights, loss history, validation, energy balance, probe position and any current fit and readings. Probe CSV contains 101 samples over time. Field CSV contains 9,261 nodes at the current time. Keep the JSON with each CSV to preserve settings. Data stay local. Reloading clears unsaved changes.

## Reproduce the research

Run from this directory with Node.js 22 or newer. The development tests used Node.js 24.

```sh
node --test tests.js
node experiments.js
node build.js
```

The second command replaces benchmark.csv and inverse-study.csv with freshly calculated results. The third rebuilds the portable HTML. Browsers and Node can give slightly different results because of floating-point functions and step acceptance.

| File | Purpose |
|---|---|
| physics.js | Neural training, spatial expansion, heat balance, inverse fit and two reference calculations |
| app.js | Controls, input handling, charts, experiment workflow and exports |
| render.js | Canvas cutaway, slices, flux direction and plots |
| index.html and style.css | Layout and controls |
| tests.js | Numerical regression and consistency checks |
| experiments.js | Model comparison and synthetic sensor study |
| REPORT.md | Mathematical derivation, results, limitations and discussion |

The project is independent of the existing 1D TensorFlow application. The model uses a spatial basis and a neural time response shared by all modes. Material presets are illustrative constants. This is a numerical study with optional manual sensor input. It has no device connection or physical calibration.

## Fluids and thermal-system design

Select **Fluids** in the top navigation. The initial case heats liquid water in one rectangular duct using an external jacket. Inputs are at the left on desktop and below the results on small screens. Press **Solve channel** after editing. The model accepts aspect ratios from 1:4 to 4:1 and Reynolds numbers below 2,000.

1. **3D channel** lets you examine a 3D temperature field, axial speed and pressure relative to the outlet. Move the height control to cut the duct horizontally. Move the axial slider to inspect a different section. Click a cross-section cell to see the local temperature and velocity. Tracers are scaled by the mean speed. Their playback time is illustrative.
2. **Design study** compares speed, bulk outlet, pressure drop, heat duty and hydraulic pump power. Enter a maximum bulk temperature and pressure loss. The suggested speed minimizes pumping power among feasible sampled speeds. Select it and inspect the grid refinement results before drawing conclusions.
3. **Heat exchanger** uses the channel outlet as its hot inlet. Set cold-stream properties, overall conductance per area, area and desired hot outlet. Switch between parallel and counterflow. The calculated area refers to the target, while the curves refer to the entered area.
4. **Solid heat handoff** starts in Simulator. Pick an instant, open Fluids and press **Use solid heat as heater load**. The app distributes the entire instantaneous outward power across the bottoms of identical channels, 16 by default. Change the channel count in heater mode. Return to the solid and repeat the transfer to update the snapshot. The original solid stays unchanged.
5. **Exports** include the 3D field, bulk profile, sweep, exchanger curves and run JSON. Visit Design study and Heat exchanger to populate those sections of the run JSON. The JSON stores SI dimensions and viscosity, temperatures in °C, per-channel heater load and channel count. Its channel summary is per duct. Bank totals in the interface scale mass flow, hydraulic power and heat duty by the count. The exchanger receives the combined flow.

The fluid implementation lives in fluids.js and flow-ui.js. Running node experiments.js also regenerates channel-study.csv (24 fluid cases) and exchanger-study.csv (12 exchanger cases). The benchmark heater loads are per duct. Example properties are editable and approximate. The program does not provide equipment ratings, safety limits, turbulence, boiling or pump efficiency models.
