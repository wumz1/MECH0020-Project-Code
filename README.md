## Requirements

- Python 3.10 or newer is recommended.
- Windows, macOS, or Linux can run the Python scripts.
- MATLAB is only needed for the optional camera-calibration files.
- A GPU is optional. The ML scripts can run on CPU, but training is slower.

Install the core Python dependencies in a virtual environment:

```powershell
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy opencv-python matplotlib pillow scipy torch
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

If PyTorch installation fails on your device, use the installation command recommended for your operating system at <https://pytorch.org/get-started/locally/>.

## Quick Start

Run the real-time app from this project root:

```powershell
python "app\app.py"
```

On Windows, the app can also be launched with:

```powershell
"app\launch_realtime_app.bat"
```

Run one synthetic tracking case:

```powershell
python "synthetic\generate_synthetic_3d.py" --name demo --axis "1,0,0" --rpm 250 --pose-method pnp
```

Run the default stationary spin test set:

```powershell
python "synthetic\generate_synthetic_3d.py" --pose-method pnp
```