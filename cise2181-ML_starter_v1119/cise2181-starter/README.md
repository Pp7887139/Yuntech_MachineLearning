# CISE2181 Machine Learning · Fall 2026 · Defect detection on MVTec AD

Starter repository for the Topic 10 transfer-learning lab and the midterm project.

## 1. Set up (Windows cmd, ST301 or your own PC)

```bat
D:
cd \cise2181
git clone https://github.com/YunTech-CISE2181/cise2181-starter.git
cd cise2181-starter
setup_env.bat
```

`setup_env.bat` installs uv if needed, runs `uv sync` (creates `.venv` with Python 3.12 and
PyTorch for CUDA 12.8), then runs `check_env.py`. Continue only when it prints
**ALL CHECKS PASSED**. You can run the check again at any time:

```bat
uv run python check_env.py
```

Do not use `pip install`, and do not use the conda environment from last week.
Add packages with `uv add <package>` so `uv.lock` stays correct.

## 2. Data

MVTec AD is not in this repository. On ST301 it is at `D:\datasets\mvtec_ad`
(set `DATA_ROOT` in the notebook if it is elsewhere). On your own PC, download it
from mvtec.com and put it in `data\mvtec_ad`.

## 3. Run the lab

```bat
uv run jupyter lab
```

Open `notebooks/Topic10_Transfer_Learning_MVTecAD.ipynb` and run the cells in order.
Stop Jupyter with Ctrl+C in the cmd window, then answer `y`.

## 4. Save your work

```bat
git status
git add notebooks
git commit -m "Run Topic 10 lab on my three categories"
git push
```

Clear notebook outputs (Kernel > Restart Kernel and Clear Outputs) before committing a notebook.

## 5. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `'uv' is not recognized` | Close cmd, open a new one, run `setup_env.bat` again |
| `uv sync` stops with a network or timeout error | Run it again; it resumes. If it keeps failing, use Google Colab (below) and tell the TA |
| check_env: PyTorch cannot see a GPU, or no kernels for `sm_120` | An old or CPU-only PyTorch: delete the `.venv` folder and run `setup_env.bat` |
| Jupyter shows the GPU warning but check_env passes | Jupyter was not started with `uv run jupyter lab`; restart it that way |
| A conda environment is active (`(base)` in the prompt) | Run `conda deactivate`, then `setup_env.bat` |
| Data not found | Set `DATA_ROOT` in §2 of the notebook to the folder that contains `tile`, `bottle`, ... |
| `git push` returns 403 | You are pushing to the read-only starter: `git remote set-url origin <your repo URL>` |

**Why not conda?** PyTorch no longer publishes new versions on its own conda channel, so
`conda install pytorch ...` installs an old build that does not support the RTX PRO 4000
(Blackwell). uv installs the official CUDA 12.8 build directly.

**Fallback: Google Colab.** Upload the notebook to Colab, choose a GPU runtime, and put the
MVTec AD archive in your Google Drive (see §2 of the notebook). Nothing needs installing.

Reference: Git tutorial, https://git-scm.com/docs/gittutorial
