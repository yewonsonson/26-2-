"""Inspect the active Python environment; optionally test a tiny CUDA backward pass.

No installation, downloads, simulator launches, or system changes are performed.
The JSON describes the machine where this script actually runs.
"""
import argparse
import datetime
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


PACKAGES = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("numpy", "numpy"),
    ("h5py", "h5py"),
    ("mujoco", "mujoco"),
    ("robosuite", "robosuite"),
    ("robomimic", "robomimic"),
    ("imageio", "imageio"),
)


def run_bounded(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=12)
        return {"returncode": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except Exception as exc:
        return {"error": "{}: {}".format(type(exc).__name__, exc)}


def inspect_environment():
    packages = {}
    for distribution, module in PACKAGES:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        try:
            importable = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            importable = False
        packages[distribution] = {"version": version, "module_found": importable}
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "operating_system": platform.system(),
        "machine_architecture": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "environment_prefix": sys.prefix,
        "base_python_prefix": sys.base_prefix,
        "packages_in_this_python_only": packages,
        "cuda_smoke": {"status": "not_requested"},
        "vision_smoke": {"status": "not_requested"},
        "not_checked": ["other virtual environments or containers", "headless rendering",
                        "Lift dataset", "BC-RNN training", "policy success"],
    }
    executable = shutil.which("nvidia-smi")
    report["gpu_driver_query"] = run_bounded([
        executable, "--query-gpu=name,driver_version,memory.total", "--format=csv"
    ]) if executable else {"status": "nvidia-smi_not_found_in_this_environment"}
    return report


def cuda_smoke():
    try:
        import torch
        details = {"torch_version": str(torch.__version__),
                   "torch_cuda_build": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available()}
        if not details["cuda_available"]:
            return dict(details, status="failed", reason="CUDA unavailable in the active Python")
        device = torch.device("cuda:0")
        details["device_name"] = torch.cuda.get_device_name(device)
        details["device_capability"] = list(torch.cuda.get_device_capability(device))
        x = torch.randn(128, 128, device=device, requires_grad=True)
        loss = (x @ x.T).square().mean()
        loss.backward()
        torch.cuda.synchronize(device)
        finite_loss = bool(torch.isfinite(loss).item())
        finite_gradient = bool(torch.isfinite(x.grad).all().item())
        return dict(details, status="passed" if finite_loss and finite_gradient else "failed",
                    finite_loss=finite_loss, finite_gradient=finite_gradient,
                    test="128x128 float32 CUDA matmul and backward only")
    except Exception as exc:
        return {"status": "failed", "error": "{}: {}".format(type(exc).__name__, exc)}


def vision_smoke():
    try:
        import torch
        import torchvision
        model = torchvision.models.resnet18(weights=None).to("cuda:0").train()
        images = torch.rand(2, 3, 84, 84, device="cuda:0")
        prediction = model(images)
        loss = prediction.square().mean()
        loss.backward()
        torch.cuda.synchronize()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        finite = bool(torch.isfinite(loss).item()) and all(
            bool(torch.isfinite(g).all().item()) for g in gradients)
        return {"status": "passed" if finite else "failed",
                "torchvision_version": str(torchvision.__version__),
                "input_shape": list(images.shape),
                "finite_loss_and_gradients": finite,
                "test": "random-weight ResNet18 CUDA forward/backward; no weights downloaded"}
    except Exception as exc:
        return {"status": "failed", "error": "{}: {}".format(type(exc).__name__, exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-smoke", action="store_true",
                        help="Run a tiny forward/backward pass on CUDA device 0")
    parser.add_argument("--vision-smoke", action="store_true",
                        help="Test random-weight ResNet18 on two 84x84 CUDA images")
    parser.add_argument("--output", type=Path,
                        help="Optional new JSON file; refuses to overwrite an existing file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output already exists; choose a new log filename")
    report = inspect_environment()
    if args.torch_smoke or args.vision_smoke:
        report["cuda_smoke"] = cuda_smoke()
    if args.vision_smoke:
        report["vision_smoke"] = vision_smoke()
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
    print(serialized)
    return 2 if any(report[key]["status"] == "failed"
                    for key in ("cuda_smoke", "vision_smoke")) else 0


if __name__ == "__main__":
    sys.exit(main())
