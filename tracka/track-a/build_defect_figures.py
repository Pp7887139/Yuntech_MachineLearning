"""Create report figures using training examples and MVTec AD masks."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
EXAMPLES = (
    ("Tile", "tile/test/good/009.png", "tile/test/crack/015.png", "Crack"),
    ("Bottle", "bottle/test/good/007.png", "bottle/test/broken_large/015.png", "Broken rim"),
    ("Hazelnut", "hazelnut/test/good/007.png", "hazelnut/test/cut/003.png", "Cut"),
)


def read_image(path, mode="RGB"):
    with Image.open(DATA / path) as image:
        return image.convert(mode).resize((224, 224), Image.Resampling.LANCZOS if mode == "RGB" else Image.Resampling.NEAREST)


def panel(ax, image, title):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10, pad=4)
    ax.axis("off")


def main():
    with (RESULTS / "splits.csv").open(newline="", encoding="utf-8") as handle:
        train = {r["path"] for r in csv.DictReader(handle) if r["split"] == "train"}

    fig, axes = plt.subplots(3, 3, figsize=(6.6, 5.3), layout="constrained")
    for (category, good, bad, defect), row in zip(EXAMPLES, axes):
        assert good in train and bad in train
        path = Path(bad)
        mask = Path(path.parts[0], "ground_truth", path.parts[2], path.stem + "_mask.png")
        panel(row[0], read_image(good), category + " / good")
        panel(row[1], read_image(bad), defect)
        panel(row[2], read_image(mask, "L"), "Defect mask")
    fig.savefig(RESULTS / "defect_gallery.png", dpi=200, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

    _, _, defect_path, _ = EXAMPLES[0]
    original = read_image(defect_path)
    variants = (
        ("Original", original),
        ("Random crop", original.crop((22, 15, 202, 195)).resize((224, 224), Image.Resampling.BILINEAR)),
        ("Color jitter", ImageEnhance.Contrast(ImageEnhance.Brightness(original).enhance(1.22)).enhance(.82)),
        ("Gaussian blur", original.filter(ImageFilter.GaussianBlur(2.5))),
        ("Horizontal flip", ImageOps.mirror(original)),
    )
    fig, axes = plt.subplots(1, 5, figsize=(8.5, 2), layout="constrained")
    for ax, (title, image) in zip(axes, variants):
        panel(ax, image, title)
    fig.savefig(RESULTS / "augmentation_gallery.png", dpi=200, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
