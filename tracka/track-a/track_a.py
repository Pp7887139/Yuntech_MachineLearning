from pathlib import Path
from itertools import product
import copy
import csv
import json
import os
import random
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("tile", "bottle", "hazelnut")
AUGS = ("crop", "jitter", "blur", "flip")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([.485, .456, .406], device=DEVICE)[None, :, None, None]
STD = torch.tensor([.229, .224, .225], device=DEVICE)[None, :, None, None]


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_category(root, category):
    paths = sorted((root / category / "test").glob("*/*.png"))
    types = [p.parent.name for p in paths]
    ids = np.arange(len(paths))
    development, held = train_test_split(
        ids, train_size=.5, random_state=42, stratify=types
    )
    train, val = train_test_split(
        development, test_size=.2, random_state=42,
        stratify=np.array(types)[development],
    )
    return paths, {"train": train, "val": val, "held": held}


def tensors(paths, ids):
    images = []
    for i in ids:
        with Image.open(paths[i]) as image:
            images.append(np.array(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))
    inputs = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(DEVICE)
    labels = torch.tensor([int(paths[i].parent.name != "good") for i in ids], device=DEVICE)
    return inputs, labels


def transform(name):
    return {
        "none": nn.Identity(),
        "crop": T.RandomResizedCrop(224, scale=(.50, 1), antialias=True),
        "jitter": T.ColorJitter(brightness=.3, contrast=.3, saturation=.3, hue=.08),
        "blur": T.GaussianBlur(9, sigma=(.5, 3.0)),
        "flip": T.RandomHorizontalFlip(),
    }[name]


def scores(model, data):
    model.eval()
    images, labels = data
    with torch.inference_mode():
        logits = torch.cat([model((batch.float() / 255 - MEAN) / STD)
                            for batch in images.split(32)])
    return labels.cpu().numpy(), logits.softmax(1)[:, 1].cpu().numpy(), nn.functional.cross_entropy(logits, labels).item()


def train_model(data, mode, hp, aug, seed, epochs, patience):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = models.resnet18(weights=None if mode == "scratch" else models.ResNet18_Weights.IMAGENET1K_V1)
    if mode == "frozen":
        model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(DEVICE, memory_format=torch.channels_last)
    name, lr, wd = hp
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = (torch.optim.SGD(parameters, lr=lr, weight_decay=wd, momentum=.9)
                 if name == "SGD" else torch.optim.AdamW(parameters, lr=lr, weight_decay=wd))
    augment = transform(aug)
    images, labels = data["train"]
    history = []
    best_loss, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.eval() if mode == "frozen" else model.train()
        losses = []
        for ids in torch.randperm(len(labels), device=DEVICE).split(16):
            batch = images[ids].float() / 255
            if aug != "none":
                batch = torch.stack([augment(image) for image in batch])
            optimizer.zero_grad(set_to_none=True)
            output = model((batch - MEAN) / STD)
            loss = nn.functional.cross_entropy(output, labels[ids])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(ids))
        y, s, val_loss = scores(model, data["val"])
        history.append(dict(epoch=epoch, train_loss=torch.stack(losses).sum().item() / len(labels),
                            val_loss=val_loss, val_auc=roc_auc_score(y, s)))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    return model, history, best_epoch


def crop_evidence(root, paths, train, output):
    for i in train:
        p = paths[i]
        mask_path = root / "tile" / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
        if not mask_path.exists():
            continue
        with Image.open(mask_path) as mask_file:
            mask = np.asarray(mask_file.convert("L")) > 0
        height, width = mask.shape
        h, w = int(height * .72), int(width * .72)
        for top, left in product((0, height - h), (0, width - w)):
            if mask[top:top+h, left:left+w].any():
                continue
            with Image.open(p) as image:
                cropped = image.crop((left, top, left+w, top+h))
                boxed = image.copy()
                from PIL import ImageDraw
                ImageDraw.Draw(boxed).rectangle((left, top, left+w-1, top+h-1), outline="cyan", width=8)
                fig, axs = plt.subplots(1, 3, figsize=(8, 2.7))
                for ax, im, title in zip(axs, (boxed, mask, cropped),
                                         ("Original / crop box", "Ground-truth mask", "Crop (zero defect pixels)")):
                    ax.imshow(im, cmap="gray")
                    ax.set_title(title, fontsize=9)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(output / "crop_evidence.png", dpi=160)
                plt.close(fig)
            return {"path": p.relative_to(root).as_posix(), "crop": [left, top, w, h]}
    raise RuntimeError("No corner crop excluded the entire training defect mask")


def metrics(y, s, threshold):
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    tn, fp, fn, tp = confusion_matrix(y, s >= threshold, labels=[0, 1]).ravel()
    return dict(auc=roc_auc_score(y, s), recall_at_10far=float(tpr[fpr <= .10].max()),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                recall=tp / (tp + fn), far=fp / (fp + tn))


def run(root, output, epochs=30, patience=6):
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    splits = {c: load_category(root, c) for c in CATEGORIES}
    split_rows = [
        dict(category=c, split=s, defect_type=paths[i].parent.name,
             path=paths[i].relative_to(root).as_posix())
        for c, (paths, groups) in splits.items()
        for s, ids in groups.items() for i in ids
    ]
    save_csv(output / "splits.csv", split_rows)
    paths, groups = splits["tile"]
    evidence = crop_evidence(root, paths, groups["train"], output)
    print(f"Device: {DEVICE}. Split sizes: " + str({c: {s: len(ix) for s, ix in g.items()} for c, (_, g) in splits.items()}), flush=True)

    def development(c):
        paths, groups = splits[c]
        return {s: tensors(paths, groups[s]) for s in ("train", "val")}

    tile = development("tile")
    grid = []
    for idx, hp in enumerate(product(("SGD", "AdamW"), (1e-3, 1e-4, 1e-5), (0., .05))):
        model, history, epoch = train_model(tile, "full", hp, "none", 0, epochs, patience)
        row = dict(optimizer=hp[0], lr=hp[1], wd=hp[2], epoch=epoch,
                   val_auc=history[epoch-1]["val_auc"], val_loss=history[epoch-1]["val_loss"])
        grid.append(row)
        save_csv(output / "hp_study.csv", grid)
        save_csv(output / f"hp_curve_{idx:02d}.csv", history)
        torch.save(model.state_dict(), checkpoints / f"hp_{idx:02d}.pt")
        print("Tune", idx + 1, row, flush=True)
    rank = sorted(range(len(grid)), key=lambda i: (-grid[i]["val_auc"], grid[i]["val_loss"], i))
    winner = rank[0]
    best = grid[winner]
    hp = (best["optimizer"], best["lr"], best["wd"])
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65))
    for ax, idx, title in zip(axes, (winner, rank[-1]), ("Best validation AUROC", "Worst validation AUROC")):
        with (output / f"hp_curve_{idx:02d}.csv").open() as f:
            rows = list(csv.DictReader(f))
        for field in ("train_loss", "val_loss"):
            ax.plot([int(r["epoch"]) for r in rows], [float(r[field]) for r in rows], label=field)
        ax.set(xlabel="Epoch", ylabel="Cross-entropy", title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "hp_curves.png", dpi=160)
    plt.close(fig)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    config = dict(categories=CATEGORIES, seeds=[0, 1, 2], split_seed=42, epochs=epochs,
                  patience=patience, batch_size=16, resolution=224, best_hp=hp, device=str(DEVICE),
                  torch=torch.__version__, commit=commit.stdout.strip() or None, crop_evidence=evidence)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    configs = []
    conditions = [("scratch", "none"), ("frozen", "none"), ("full", "none")]
    conditions += [("full", aug) for aug in AUGS]
    for c in CATEGORIES:
        dev = tile if c == "tile" else development(c)
        for seed, (mode, aug) in product(range(3), conditions):
            key = f"{c}_{seed}_{mode}_{aug}"
            if (c, seed, mode, aug) == ("tile", 0, "full", "none"):
                model = models.resnet18(num_classes=2).to(DEVICE)
                model.load_state_dict(torch.load(checkpoints / f"hp_{winner:02d}.pt", map_location=DEVICE))
                epoch = best["epoch"]
            else:
                model, history, epoch = train_model(dev, mode, hp, aug, seed, epochs, patience)
                save_csv(output / f"curve_{key}.csv", history)
            y, s, _ = scores(model, dev["val"])
            fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
            eligible = np.flatnonzero(fpr <= .10)
            chosen = eligible[np.argmax(tpr[eligible])]
            threshold = float(thresholds[chosen])
            configs.append(dict(category=c, seed=seed, mode=mode, aug=aug, epoch=epoch,
                                val_auc=roc_auc_score(y, s), threshold=threshold, key=key))
            torch.save(model.state_dict(), checkpoints / f"{key}.pt")
            save_csv(output / "validation_runs.csv", configs)
            print("Train", len(configs), key, "epoch", epoch, flush=True)

    results, errors = [], []
    for c, (paths, groups) in splits.items():
        held = tensors(paths, groups["held"])
        for row in (r for r in configs if r["category"] == c):
            model = models.resnet18(num_classes=2).to(DEVICE)
            model.load_state_dict(torch.load(checkpoints / f'{row["key"]}.pt', map_location=DEVICE))
            y, s, _ = scores(model, held)
            threshold = row["threshold"]
            results.append({**row, **metrics(y, s, threshold)})
            if (row["mode"], row["aug"]) == ("full", "none"):
                for i, label, score in zip(groups["held"], y, s):
                    p = paths[i]
                    kind = "FN" if label and score < threshold else "FP" if not label and score >= threshold else ""
                    if kind:
                        errors.append(dict(kind=kind, path=p.relative_to(root).as_posix(),
                                           category=c, seed=row["seed"], score=float(score),
                                           threshold=threshold, margin=abs(float(score)-threshold)))
    save_csv(output / "held_results.csv", results)
    summary = []
    for mode, aug in conditions:
        category_runs = {
            c: [r for r in results if (r["category"], r["mode"], r["aug"]) == (c, mode, aug)]
            for c in CATEGORIES
        }
        for c in (*CATEGORIES, "macro"):
            row = dict(category=c, mode=mode, aug=aug)
            for field in ("auc", "recall_at_10far", "recall", "far", "tn", "fp", "fn", "tp"):
                values = ([r[field] for r in category_runs[c]] if c != "macro"
                          else np.mean([[r[field] for r in category_runs[k]] for k in CATEGORIES], axis=0))
                row.update({field+"_mean": np.mean(values), field+"_std": np.std(values, ddof=1)})
            summary.append(row)
    save_csv(output / "summary.csv", summary)
    selected = []
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.7))
    for kind, axes_row in zip(("FN", "FP"), axes):
        seen = set()
        candidates = []
        for error in sorted((e for e in errors if e["kind"] == kind), key=lambda e: -e["margin"]):
            if error["path"] not in seen:
                seen.add(error["path"])
                candidates.append(error)
        for idx, ax in enumerate(axes_row):
            ax.axis("off")
            if idx >= len(candidates):
                ax.set_title(f"No further {kind}", fontsize=9)
                continue
            error = candidates[idx]
            selected.append(error)
            with Image.open(root / error["path"]) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_title(f'{kind} {error["category"]} | p={error["score"]:.3f}', fontsize=9)
    if selected:
        save_csv(output / "error_examples.csv", selected)
    fig.tight_layout()
    fig.savefig(output / "errors.png", dpi=160)
    plt.close(fig)
    print("Completed 12 tuning runs and 63 held-out evaluations.", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()
    run(args.data, args.output, args.epochs, args.patience)

