from pathlib import Path
import ast
import base64
import csv
import io
import json
import textwrap

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader

root = Path(__file__).resolve().parent
source = (root / "track_a.py").read_text(encoding="utf-8-sig")
lines = source.splitlines()
nodes = ast.parse(source).body
sections = {
    "save_csv": "Data split and image preprocessing",
    "train_model": "Model training and validation checkpoint",
    "crop_evidence": "Augmentation evidence and evaluation metrics",
    "run": "Hyperparameter study, final comparisons, and held-out evaluation",
}
cells = []


def add(kind, content):
    cell = dict(cell_type=kind, metadata={}, source=content.splitlines(keepends=True),
                id=f"track-a-{len(cells):02d}")
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
        compile(content, "<notebook>", "exec")
    cells.append(cell)


add("markdown", "# MVTec AD Track A\nTile, bottle and hazelnut. Run these cells in Google Colab or local Jupyter. The official test images are re-split by defect type. The holdout is scored only after all model training and validation decisions are complete.")
add("markdown", '## 執行環境 | Runtime environment\n\n- **Google Colab**：選擇「執行階段 → 變更執行階段類型 → GPU」（T4 即可）。把 MVTec AD 的 .tar 或 .tar.xz 放進「我的雲端硬碟」，開啟本 Notebook，執行下方資料設定格並授權掛載 Google Drive。Colab 路徑使用現有的 PyTorch、torchvision、NumPy、Pillow、Matplotlib 和 scikit-learn。\n- **ST301（RTX PRO 4000 Blackwell，24 GB）**：解壓縮交件包，在 Windows 命令提示字元切到包含 Track_A.ipynb、pyproject.toml 和 uv.lock 的 track-a 資料夾，再執行下列指令。套件由課程 starter 的 uv.lock 鎖定，Windows／Linux 使用 CUDA 12.8 套件來源。\n\n```bat\nuv sync --locked\nuv run --locked jupyter lab\n```\n\n在 JupyterLab 開啟 Track_A.ipynb，使用這個專案環境的 Python 3 核心。資料解壓到 data/tile、data/bottle、data/hazelnut，或在下方設定格指定 ARCHIVE。畫面出現 Device: cuda 表示使用 GPU。\n\n**本次已儲存的結果**是在本機 NVIDIA GeForce RTX 2080 SUPER（8 GB）上實際執行，使用 Python 3.12.10、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128。下方保留 21 格的執行編號、訓練紀錄和圖表。')
first = next(n.lineno for n in nodes if isinstance(n, ast.FunctionDef))
add("code", "\n".join(lines[: first - 1]).replace("Path(__file__).resolve().parent", "Path.cwd()").rstrip())
add("markdown", "## Set up the dataset\nOn Colab, select a GPU runtime. Upload the supplied .tar or .tar.xz to My Drive and set ARCHIVE if it is in a subfolder. If you already have the extracted dataset, point DATA_ROOT at the folder containing tile, bottle and hazelnut. In local Jupyter, open this notebook from the project folder.")
add("code", '''from datetime import datetime
import tarfile

try:
    from google.colab import drive
except ImportError:
    drive = None

archive_names = ("mvtec_anomaly_detection.tar.xz", "mvtec_anomaly_detection.tar")
if drive is not None:
    drive.mount("/content/drive")
    archive_folder = Path("/content/drive/MyDrive")
    DATA_ROOT = Path("/content/mvtec_track_a")
else:
    archive_folder = ROOT.parent / "data"
    DATA_ROOT = ROOT / "data"

# Edit this path if the archive is stored in a different location.
ARCHIVE = next((archive_folder / name for name in archive_names
                if (archive_folder / name).is_file()), archive_folder / archive_names[0])
OUTPUT = ROOT / "reruns" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def data_ready(root):
    return all(any((root / name / "test" / "good").glob("*.png"))
               and any((root / name / "ground_truth").glob("*/*_mask.png"))
               for name in CATEGORIES)


if not data_ready(DATA_ROOT):
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Set ARCHIVE to your MVTec AD archive. Tried: {ARCHIVE}")
    with tarfile.open(ARCHIVE, "r|*") as archive:
        selected = (member for member in archive
                    if set(CATEGORIES).intersection(Path(member.name).parts)
                    and {"test", "ground_truth"}.intersection(Path(member.name).parts))
        archive.extractall(DATA_ROOT, members=selected, filter="data")
    if not data_ready(DATA_ROOT):
        raise ValueError("Set DATA_ROOT to the directory containing tile, bottle and hazelnut.")

print("Dataset:", DATA_ROOT)
print("Device:", DEVICE)
print("Run folder:", OUTPUT)''')
for n in nodes:
    if isinstance(n, ast.FunctionDef):
        if n.name in sections:
            add("markdown", "## " + sections[n.name])
        add("code", "\n".join(lines[n.lineno - 1:n.end_lineno]))
add("markdown", "## Run all experiments")
add("code", '''for category in CATEGORIES:
    _, groups = load_category(DATA_ROOT, category)
    print(category, {name: len(ids) for name, ids in groups.items()})

run(DATA_ROOT, OUTPUT)''')
add("markdown", "## Results from the completed run\nSaved outputs below were generated from the completed Track A experiment. After a new run, execute these result cells again to display its outputs.")
add("code", '''with (OUTPUT / "summary.csv").open() as summary_file:
    summary = list(csv.DictReader(summary_file))

print(f'{"Mode":12} {"AUROC":16} {"Recall at 10% FAR"}')
for row in summary:
    if row["category"] == "macro" and row["aug"] == "none":
        auc = f'{float(row["auc_mean"]):.3f} +/- {float(row["auc_std"]):.3f}'
        recall = f'{float(row["recall_at_10far_mean"]):.3f} +/- {float(row["recall_at_10far_std"]):.3f}'
        print(f'{row["mode"]:12} {auc:16} {recall}')''')
from contextlib import redirect_stdout
printed = io.StringIO()
with redirect_stdout(printed):
    exec("".join(cells[-1]["source"]), {"OUTPUT": root / "results", "csv": csv})
cells[-1]["outputs"].append(dict(output_type="stream", name="stdout", text=printed.getvalue()))

add("markdown", "## Regenerate the example galleries\nThese training examples show normal and defective samples, mask annotations, and four possible augmentations.")
gallery_source = (root / "build_defect_figures.py").read_text(encoding="utf-8")
gallery_source = gallery_source[:gallery_source.index('if __name__ == "__main__":')]
gallery_source = gallery_source.replace('ROOT = Path(__file__).resolve().parent', '')
gallery_source = gallery_source.replace('DATA = ROOT / "data"', 'DATA = DATA_ROOT')
gallery_source = gallery_source.replace('RESULTS = ROOT / "results"', 'RESULTS = OUTPUT')
add("code", gallery_source.rstrip() + "\n\nmain()")

add("code", "from IPython.display import Image as DisplayImage, display")
figures = (
    ("Normal and defective images with pixel masks", "defect_gallery.png",
     "Each row uses two separate training images. White mask pixels locate the defect."),
    ("Best and worst tuning runs", "hp_curves.png",
     "The candidates were ranked by validation AUROC and validation loss."),
    ("Augmentation examples on a tile crack", "augmentation_gallery.png",
     "Original, crop, color jitter, blur, and horizontal flip."),
    ("A crop that removes the defect", "crop_evidence.png",
     "The cyan box retains zero pixels from the defect mask."),
    ("Held-out misses and false alarms", "errors.png",
     "The first row shows false negatives and the second row shows false positives."),
)
for title, filename, description in figures:
    add("markdown", f"### {title}\n{description}")
    add("code", f'display(DisplayImage(filename=str(OUTPUT / "{filename}"), width=720))')
    png = (root / "results" / filename).read_bytes()
    cells[-1]["outputs"].append(dict(
        output_type="display_data", metadata={"image/png": {"width": 720}},
        data={"image/png": base64.b64encode(png).decode("ascii"), "text/plain": title},
    ))
add("markdown", "## Save results from Colab\nThis writes the result tables, split manifest, and plots to My Drive. The large model checkpoints stay in the session.")
add("code", '''from zipfile import ZipFile, ZIP_DEFLATED

if drive is not None:
    destination = archive_folder / f"Track_A_results_{OUTPUT.name}.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as package:
        for artifact in sorted(OUTPUT.iterdir()):
            if artifact.is_file():
                package.write(artifact, artifact.name)
    print("Saved:", destination)''')
notebook = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, nbformat=4, nbformat_minor=5)
(root / "Track_A.ipynb").write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")

pdf = canvas.Canvas(str(root / "Track_A_notebook_code.pdf"), pagesize=A4)
pdf.setTitle("MVTec AD Track A - Notebook and Results")
width, height = A4
page = 0
y = 0


def new_page():
    global page, y
    if page:
        pdf.showPage()
    page += 1
    pdf.setFillColor(HexColor("#183050"))
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(38, height - 34, "MVTec AD Track A | Notebook and results")
    pdf.setStrokeColor(HexColor("#bfcde0"))
    pdf.line(38, height - 45, width - 38, height - 45)
    pdf.setFont("Helvetica", 8)
    pdf.drawRightString(width - 38, 25, str(page))
    y = height - 62


def line(text, code=False, number=None):
    global y
    if y < 42:
        new_page()
    if code:
        pdf.setFillColor(HexColor("#f2f4f7"))
        pdf.rect(62, y - 2.5, width - 100, 10.5, fill=True, stroke=False)
        pdf.setFont("Courier", 7.5)
        if number is not None:
            pdf.setFillColor(HexColor("#596a7d"))
            pdf.drawRightString(58, y, str(number))
        pdf.setFillColor(HexColor("#141d2d"))
        pdf.drawString(67, y, text)
    else:
        pdf.setFont("Helvetica-Bold", 9)
        pdf.setFillColor(HexColor("#213d63"))
        pdf.drawString(38, y, text)
    y -= 10.5


new_page()
code_cell = 0
for index, cell in enumerate(cells):
    contents = "".join(cell["source"])
    if cell["cell_type"] == "markdown":
        required = 72
        if contents.startswith("### "):
            output = cells[index + 1]["outputs"][0]
            picture = ImageReader(io.BytesIO(base64.b64decode(output["data"]["image/png"])))
            w, h = picture.getSize()
            required = 110 + min(330, h * (width - 112) / w)
        if y < required:
            new_page()
        for row in textwrap.wrap(contents.replace("\n", " ").lstrip("# "), 108):
            line(row)
    else:
        if y < 66:
            new_page()
        code_cell += 1
        line(f"Code cell {code_cell}")
        for n, row in enumerate(contents.splitlines(), 1):
            pieces = textwrap.wrap(row, 108, replace_whitespace=False, drop_whitespace=False,
                                   break_on_hyphens=False) or [""]
            for idx, piece in enumerate(pieces):
                line(piece, True, n if idx == 0 else None)
        for output in cell["outputs"]:
            if output["output_type"] == "stream":
                line("Output")
                for row in output["text"].splitlines():
                    line(row, code=True)
            elif output["output_type"] == "display_data":
                picture = ImageReader(io.BytesIO(base64.b64decode(output["data"]["image/png"])))
                native_width, native_height = picture.getSize()
                scale = min((width - 112) / native_width, 330 / native_height)
                display_width, display_height = native_width * scale, native_height * scale
                if y - display_height < 48:
                    new_page()
                    line(output["data"]["text/plain"])
                pdf.drawImage(picture, (width - display_width) / 2, y - display_height,
                              width=display_width, height=display_height, mask="auto")
                y -= display_height + 8
    y -= 7
pdf.save()
