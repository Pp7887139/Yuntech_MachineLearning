# CISE2181 Midterm | Track A

Supervised binary defect classification for MVTec AD tile, bottle, and hazelnut.

## Run in Google Colab

Open Track_A.ipynb in Colab and select a GPU runtime. Place the supplied mvtec_anomaly_detection.tar or mvtec_anomaly_detection.tar.xz in My Drive. If it lives in a subfolder, adjust ARCHIVE in the setup cell. Run the notebook cells in order and authorize the Google Drive mount when prompted. The notebook extracts only the selected categories, trains on the fixed development splits, and can save a results ZIP back to My Drive. The first pretrained run downloads the ResNet-18 ImageNet weights.

## ST301 Jupyter environment

In the extracted track-a folder use uv sync --locked and then uv run --locked jupyter lab. This package includes the course starter pyproject.toml, uv.lock, and Python 3.12 selection. They specify the classroom environment. The already executed notebook records the separate local run (RTX 2080 SUPER, Python 3.12.10, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128).

## Reproduce

In a Python 3.12 environment, install the packages in `requirements.txt`. For NVIDIA GPU training, install the matching CUDA builds of PyTorch and torchvision before installing the requirements. A CPU fallback is available.

Extract the three categories from the supplied archive into `data/`. Each category needs the official `test/` and `ground_truth/` directories. If the archive is in the parent directory's data folder, run this from the project folder:

```sh
python -c "import tarfile; t=tarfile.open('../data/mvtec_anomaly_detection.tar.xz','r|xz'); t.extractall('data',members=(m for m in t if {'tile','bottle','hazelnut'}.intersection(m.name.split('/')) and {'test','ground_truth'}.intersection(m.name.split('/'))),filter='data')"
```

Run `python track_a.py` from this folder, or open `Track_A.ipynb` and run all cells with this folder as the notebook working directory. To use a different extraction location, run `python track_a.py --data PATH`. Set `--output` to a fresh directory for an independent rerun. The first pretrained run needs access to the torchvision ImageNet ResNet-18 weights.

The data split is shared by all three model seeds and stored in `results/splits.csv`. Optimization and operating thresholds use validation data. Held-out inference runs after all configurations are finalized. The ROC-based recall at 10% FAR and confusion-matrix metrics at the validation-selected threshold are separate outputs. `summary.csv` gives means and sample standard deviations by category and a per-seed macro-average. Checkpoints and dataset files are excluded from Git.

The experimental protocol follows the CISE2181 Midterm Project and Topic 10 course notebook. Cite Bergmann et al., MVTec AD (CVPR 2019 and IJCV 2021), when using the dataset. The archive is licensed CC BY-NC-SA 4.0.

## Results and submission files

- Track_A_report.pdf is the four-page IEEE conference report. The author block can be edited in report_template.tex.
- Track_A.ipynb is the fully executed local CUDA notebook. It retains execution counts and the original training and figure outputs.
- Track_A_notebook_code.pdf uses Jupyter's classic HTML template and prints the source and saved results inline. The .ipynb includes the same figures as display outputs.
- results/hp_study.csv and results/hp_curve_*.csv record the validation grid.
- results/held_results.csv and results/summary.csv give held-out per-seed metrics and aggregates.
- results/crop_evidence.png and results/errors.png include images from the MVTec AD dataset by Bergmann et al., distributed under CC BY-NC-SA 4.0.

To rebuild the report, run python build_report.py followed by tectonic Track_A_report.tex. To rebuild the notebook, install reportlab and run python export_notebook.py. For the classic Jupyter print layout, run jupyter nbconvert --to html --template classic Track_A.ipynb, then print the exported HTML as PDF.

The report embeds Traditional Chinese author names. On Windows, copy C:/Windows/Fonts/kaiu.ttf into this folder before compiling the TeX source. The fallback uses FandolSong-Regular.otf. The compiled PDF already embeds the author glyphs.

Run python build_defect_figures.py to regenerate the two galleries from the local training images and MVTec AD masks. The galleries use MVTec AD images by Bergmann et al. under CC BY-NC-SA 4.0.
