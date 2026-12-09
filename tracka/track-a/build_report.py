import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "results" / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(columns, headings, rows):
    end = r" \\"
    return "\n".join([r"\begin{tabular}{" + columns + "}", r"\hline",
                      " & ".join(headings) + end, r"\hline",
                      *(" & ".join(map(str, row)) + end for row in rows),
                      r"\hline", r"\end{tabular}"])


def stat(row, key, decimals=3):
    return f"${float(row[key+'_mean']):.{decimals}f}\\pm{float(row[key+'_std']):.{decimals}f}$"


def main():
    data, hp, held, summary = map(read, ("splits", "hp_study", "held_results", "summary"))
    cats = dict(tile="Tile", bottle="Bottle", hazelnut="Hazelnut", macro="Macro")
    modes = dict(scratch="Scratch", frozen="Frozen", full="Fine-tuned")
    augs = dict(crop="Crop", jitter="Jitter", blur="Blur", flip="Flip")
    expected = {(c, str(s), m, a) for c in list(cats)[:3] for s in range(3)
                for m, a in ({(m, "none") for m in modes} | {("full", a) for a in augs})}
    assert len(held) == 63 and {(r["category"], r["seed"], r["mode"], r["aug"]) for r in held} == expected
    assert len(data) == len({r["path"] for r in data}) == 310
    assert len(hp) == len({(r["optimizer"], r["lr"], r["wd"]) for r in hp}) == 12
    counts = Counter((r["category"], r["split"], r["defect_type"] == "good") for r in data)
    idx = {(r["category"], r["mode"], r["aug"]): r for r in summary}
    baseline, augmented, cm, op = [], [], [], []
    for c, label in cats.items():
        full = idx[c, "full", "none"]
        for mode, name in modes.items():
            row = idx[c, mode, "none"]
            baseline.append([label, name, stat(row, "auc"), stat(row, "recall_at_10far")])
        for aug, name in augs.items():
            row = idx[c, "full", aug]
            delta = float(row["auc_mean"]) - float(full["auc_mean"])
            augmented.append([label, name, stat(row, "auc"), f"{delta:+.3f}", stat(row, "recall_at_10far")])
        cm.append([label, *(stat(full, k, 1) for k in ("tn", "fp", "fn", "tp"))])
        op.append([label, stat(full, "recall"), stat(full, "far")])
    substitutions = {
        "SPLITS": table("lrrr", ("Category", "Train", "Validation", "Held-out"),
                        [[cats[c], *(f"{counts[c,s,True]}/{counts[c,s,False]}" for s in ("train", "val", "held"))] for c in list(cats)[:3]]),
        "HP": table("lrrrrr", ("Opt.", "LR", "WD", "Epoch", "AUROC", "Loss"),
                    [[r["optimizer"], f'{float(r["lr"]):.0e}', r["wd"], r["epoch"],
                      f'{float(r["val_auc"]):.3f}', f'{float(r["val_loss"]):.3f}'] for r in hp]),
        "BASE": table("llrr", ("Category", "Mode", "AUROC", "R@10"), baseline),
        "AUG": table("llrrr", ("Category", "Aug.", "AUROC", r"$\Delta$", "R@10"), augmented),
        "CM": table("lrrrr", ("Category", "TN", "FP", "FN", "TP"), cm),
        "OP": table("lrr", ("Category", "Recall", "FAR"), op),
    }
    source = (ROOT / "report_template.tex").read_text(encoding="utf-8")
    for key, value in substitutions.items():
        source = source.replace("@" + key + "@", value)
    (ROOT / "Track_A_report.tex").write_text(source, encoding="utf-8")


if __name__ == "__main__":
    main()
