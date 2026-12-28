# EigenFlux 3D PINN

**Final-year project in heat transfer and scientific machine learning**

How much heat leaves a solid, how much water flow is needed to carry it away, and how much energy can a heat exchanger recover? EigenFlux 3D PINN connects those questions in an offline JavaScript simulator.

![Channel flow showing the temperature field in a heated water duct](docs/channel.png)

| Experiment | Method | What to inspect |
|---|---|---|
| Transient solid | Modal physics-informed neural network (PINN) | Temperature, heat flux and power balance |
| Inverse conduction | Bounded least squares | Conductivity from a sensor time series |
| Channel flow | Physics-informed velocity network and finite-volume energy solver | Pressure drop, temperature and pumping power |
| Heat recovery | Effectiveness–NTU method | Counterflow and parallel-flow sizing |

**[Research report](REPORT.md)** · [Solid benchmarks](benchmark.csv) · [Sensor study](inverse-study.csv) · [Channel study](channel-study.csv) · [Exchanger study](exchanger-study.csv)

## Run locally

Download the repository as a ZIP, extract it and open **EigenFlux-3D-PINN.html**. Alternatively, use the source files as described below.

Open **index.html** in a current desktop browser. The simulator trains on launch. It works offline with no server, Python installation or package downloads. Keep the HTML, CSS and five browser scripts together. The separate EigenFlux-3D-PINN.html build combines these files for sharing.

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
