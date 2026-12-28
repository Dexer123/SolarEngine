[Русский](README.md) | **English**

# SolarEngine

The Solar System at real scale: true planet sizes and true distances between them. Fly the camera freely, travel to any planet and speed up time.

![Saturn](docs/img/hero_saturn.png)

![Flight from Earth to Saturn](docs/img/flight_earth_saturn.gif)

## Highlights

- **Motion is computed, not drawn along fixed orbits.** Every body attracts every other one (N-body problem), integrated with the velocity Verlet method. Initial positions and velocities come from JPL Horizons (NASA) for 2026-11-21.
- **Checked against NASA data.** After one simulated year, Earth's position differs from Horizons by about 50 km on an orbit roughly 940 million km long. The remaining error comes from what the model leaves out: asteroids and relativistic corrections.
- **Comparison of numerical methods.** Euler, Verlet and Runge-Kutta 4 over intervals up to 100 years. Verlet's energy error oscillates without drift and stays below ~3e-9 over 100 years.
- **Real scale without jitter.** The GPU works in float32, which at Earth's orbit means a step of about 16 km. So all coordinates are kept in float64, the camera always sits at the origin (floating origin), and distant objects are compressed logarithmically while keeping their angular size.
- **Sandbox.** Launch your own body with the mouse, see its Hill sphere, watch collisions and mergers.

| | | |
|---|---|---|
| ![Earth](docs/img/earth.png) | ![Orbit trails](docs/img/trails.png) | ![Energy over 100 years](docs/img/energy_verlet_rk4_100y.png) |

Stack: Python, NumPy, Ursina (Panda3D), Matplotlib.

## Installation

Python 3.12 or newer is required. The easiest way is uv:

    uv sync

Or with pip:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -e .

## Running

Run from the project root, otherwise the program will not find the files in `data/`:

    python -m solarengine.main

With uv: `uv run python -m solarengine.main`.

## Controls

Camera:

- hold right mouse button - rotate
- W, A, S, D - fly, Q - up, E - down, Shift - 5x faster
- mouse wheel - flight speed; when orbiting a planet - closer or farther
- 0-9 - fly to a body: 0 - Sun, 1-8 - planets from Mercury to Neptune, 9 - Pluto; C - Moon
- X - fly to the nearest body, F - release the camera
- Z - zoom (field of view 40 or 10 degrees)
- Tab - top view and back

Time:

- Space - pause
- \+ and - - time 2x faster or slower
- R - reverse time

Display:

- T - orbit trails: off / relative to the Sun / relative to the selected body
- B - bright star labels
- H - hide or show the HUD

Your own bodies:

- in top view, hold the left button and drag - direction and speed, release - launch; right button - cancel
- while dragging, Ctrl - circular orbit speed (also shows the Hill sphere), Shift - tangential component only
- G - throw a body forward from the camera (normal view)
- V - body type (Earth, star, probe), [ and ] - lower or higher launch speed
- P - delete the selected body (in free flight - the nearest one); the Sun cannot be deleted
- L - restart

## Experiment

The scripts live in `src/solarengine/experiment/` and run without a window. Run them from the root too, for example:

    python -m solarengine.experiment.two_body_check

- `two_body_check` - Sun and Earth, circular orbit check
- `solar_system_check` - body masses and total momentum from the initial data (downloads the file from Horizons if it is missing)
- `solar_system_energy` - Sun and planets with Euler, Verlet or RK4; method, step and duration are set at the top of the file; saving to `results/` is done by the `np.savez` lines at the end (currently commented out)
- `compare_horizons` - Earth position error against Horizons for the saved runs
- `plot_energy`, `plot_100y`, `plot_error_vs_dt` - plots, saved to `docs/img/`

The runs behind the plots are already in `results/`, there is no need to recompute them.

## Project layout

- `physics/` - accelerations (N-body), integrators, collisions
- `data/` - body parameters, Horizons loading, IAU rotation model, bright stars
- `camera/` - free flight, orbiting, fly-to, top view
- `render/` - planets, Saturn's rings, sky, trails, HUD; floating origin and distance compression
- `sandbox/` - adding your own bodies, Hill sphere
- `experiment/` - computations and plots

## Data sources

- Initial conditions: JPL Horizons (NASA), https://ssd.jpl.nasa.gov/horizons/
- Planet textures: Solar System Scope, CC BY 4.0, https://www.solarsystemscope.com/textures/
- Pluto texture: USGS Astrogeology, Pluto New Horizons LORRI MVIC Global Mosaic