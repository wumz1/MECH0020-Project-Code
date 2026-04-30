
## Setup

Install dependencies from the repository root as described in the root `README.md`.

Required Python packages:

```text
numpy
opencv-python
matplotlib
scipy
```

## Run Synthetic Rendering From GitHub Clone

From the repository root:

```powershell
python "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\generate_synthetic_3d.py" --pose-method pnp
```

Example:

```powershell
python "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\generate_synthetic_3d.py" --name custom --axis "1,0,0" --rpm 500 --velocity "0,0,0" --pose-method pnp
```

For all command-line options:

```powershell
python "Design of a real-time spin rate, orientation, velocity and trajectory ball tracking system for sports training code\synthetic\generate_synthetic_3d.py" --help
```

## Key Parameters

- `--axis` sets the spin-axis unit vector in the camera frame.
- `--rpm` sets the input spin rate.
- `--velocity` sets the ball velocity vector in m s^-1 as `vx,vy,vz`.
- `--fps` sets the rendered frame rate.
- `--duration` sets the simulated duration.
- `--focal` sets focal length in pixels.
- `--num-dots` sets the number of coloured marker dots.
- `--pose-method pnp` selects the report-facing PnP tracking pipeline.

## Coordinate Conventions

- Image axes: `+u` right, `+v` down.
- Camera axes: `+X` right, `+Y` down, `+Z` forward into the scene.
- Spin axis direction follows the right-hand rule.
