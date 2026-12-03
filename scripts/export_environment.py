"""Record the active Python environment; run explicitly after intentional environment changes."""

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import subprocess
import sys

# Same project-root assumption as the notebook's ../data/raw path
project_root = Path(__file__).resolve().parents[1]

required_packages = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "shap",
    "matplotlib",
    "seaborn",
    "joblib",
    "ipykernel",
    "ipywidgets"
]

requirements = []
missing_packages = []

for package in required_packages:
    try:
        requirements.append(f"{package}=={version(package)}")
    except PackageNotFoundError:
        missing_packages.append(package)

# JupyterLab may be installed in a separate environment
try:
    requirements.append(f"jupyterlab=={version('jupyterlab')}")
except PackageNotFoundError:
    print(
        "JupyterLab is not installed in this kernel environment. "
        "Its launcher environment is separate."
    )

if missing_packages:
    raise RuntimeError(
        "Required packages not found: "
        + ", ".join(missing_packages)
    )

requirements_path = project_root / "requirements.txt"
requirements_path.write_text(
    "\n".join(requirements) + "\n",
    encoding="utf-8"
)

freeze_result = subprocess.run(
    [sys.executable, "-m", "pip", "freeze"],
    check=True,
    capture_output=True,
    text=True
)

freeze_path = project_root / "environment-freeze.txt"
freeze_path.write_text(
    freeze_result.stdout,
    encoding="utf-8"
)

print("Python version:", sys.version.split()[0])
print("Kernel executable:", sys.executable)
print("Saved:", requirements_path)
print("Saved:", freeze_path)