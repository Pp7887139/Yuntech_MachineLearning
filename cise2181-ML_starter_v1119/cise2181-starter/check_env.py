"""CISE2181 environment check. Run from the repository folder:  uv run python check_env.py"""
import os, sys, platform
from pathlib import Path

problems = []
def ok(msg):   print(f"  [OK]   {msg}")
def bad(msg, fix):
    print(f"  [FAIL] {msg}\n         fix: {fix}")
    problems.append(msg)

print("== Python ==")
print(f"  version : {platform.python_version()}")
print(f"  path    : {sys.executable}")
if ".venv" in sys.executable or os.environ.get("CONDA_DEFAULT_ENV") == "cise2181" or "google.colab" in sys.modules:
    ok("running inside the course environment")
else:
    bad("not running inside the course environment (.venv)",
        "start it with  uv run python check_env.py  /  uv run jupyter lab")

print("== Packages ==")
for mod in ["numpy", "pandas", "matplotlib", "sklearn", "PIL"]:
    try:
        m = __import__(mod); ok(f"{mod} {getattr(m, '__version__', '')}")
    except Exception as e:
        bad(f"cannot import {mod} ({e})", "run  uv sync  in the repository folder")

print("== PyTorch and GPU ==")
try:
    import torch, torchvision
    ok(f"torch {torch.__version__}, torchvision {torchvision.__version__}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        ok(f"GPU: {name} (compute capability {cap[0]}.{cap[1]})")
        if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
            bad(f"this PyTorch build has no kernels for sm_{cap[0]}{cap[1]}",
                "the environment has an old PyTorch; delete .venv and run setup_env.bat")
        else:
            x = torch.randn(256, 256, device="cuda")
            (x @ x).sum().item()
            ok("GPU computation test passed")
    else:
        bad("PyTorch cannot see a GPU" + (" (CPU-only build)" if "+cpu" in torch.__version__ else ""),
            "on ST301: delete .venv and run setup_env.bat; on a laptop without NVIDIA GPU this is expected")
except Exception as e:
    bad(f"cannot import torch ({e})", "run  uv sync  in the repository folder")

print("== MVTec AD data ==")
cands = [os.environ.get("MVTEC_ROOT", ""), "C:\機器學習\Datasets\MVTec_AD", "data/mvtec_ad", "../data/mvtec_ad"]
def is_mvtec(p):
    return p.is_dir() and any((q / "test").is_dir() for q in p.iterdir() if q.is_dir())
found = next((Path(c) for c in cands if c and is_mvtec(Path(c))), None)
if found:
    cats = sorted(p.name for p in found.iterdir() if (p / "test").is_dir())
    ok(f"found at {found.resolve()}: {len(cats)} categories")
else:
    bad("MVTec AD not found in the usual places",
        "set DATA_ROOT in the notebook, or  set MVTEC_ROOT=D:\\path\\to\\mvtec_ad  before starting Jupyter")

print()
print("ALL CHECKS PASSED" if not problems else f"{len(problems)} PROBLEM(S): fix the [FAIL] lines above, or ask the TA")
sys.exit(1 if problems else 0)
