"""Material step 03: final metrics of one trained run on the test set.

Test set (never seen during training or model selection):
  - accuracy per class, precision, F1 per class, macro-F1, overall accuracy
  - confusion matrix (counts and row-normalised) + figure
Holdout set (sources never trained on, e.g. GAPS384 = asphalt):
  - fraction classified as the right material, and what the rest became

Outputs in results/material/runs/<run>/:
  test_per_class.csv, test_confusion.csv, test_confusion_normalized.csv,
  predictions.csv, summary.json
Figure: figures/material/<run>_confusion.png
"""

import argparse
import csv
import json
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from crackseg.config import load_config, resolve
from crackseg.data import read_sample_list
from crackseg.material.data import MaterialDataset, build_transforms
from crackseg.material.metrics import confusion_matrix, normalize_rows, summarize
from crackseg.material.model import build_model, predict


def write_matrix(path, matrix, classes, fmt):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted"] + classes)
        for name, row in zip(classes, matrix):
            writer.writerow([name] + [fmt(v) for v in row])


def plot_confusion(path, cm, classes, title):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    norm = normalize_rows(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(np.nan_to_num(norm), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, f"{100 * norm[i, j]:.0f}%\n({cm[i, j]})", ha="center", va="center",
                        fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted material")
    ax.set_ylabel("True material")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/material.yaml")
    parser.add_argument("--run", required=True, help="e.g. finetune_gray")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(resolve(cfg["outputs"]["weights_dir"]) / args.run / "best.pt",
                      map_location=device, weights_only=True)
    classes, color = ckpt["classes"], ckpt["color"]
    model = build_model(len(classes), ckpt["regime"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    rows = read_sample_list(resolve(cfg["outputs"]["split_csv"]))
    root = resolve(cfg["data_root"])
    transform = build_transforms(False, ckpt["crop"])
    tcfg = cfg["train"]
    run_dir = resolve(cfg["outputs"]["runs_dir"]) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    results, predictions = {}, []
    for set_name in ("test", "holdout"):
        subset = [r for r in rows if r["set"] == set_name]
        if not subset:
            continue
        dl = DataLoader(MaterialDataset(subset, root, classes, transform, color),
                        batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"])
        y_true, y_pred = predict(model, dl, device)
        predictions += [{"image": r["image"], "source": r["source"], "set": set_name,
                         "true": r["class"], "predicted": classes[p]}
                        for r, p in zip(subset, y_pred)]
        results[set_name] = (y_true, y_pred)

    # Test: full metrics.
    y_true, y_pred = results["test"]
    cm = confusion_matrix(y_true, y_pred, len(classes))
    test = summarize(cm, classes)
    with open(run_dir / "test_per_class.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "support", "accuracy", "precision", "f1"])
        writer.writeheader()
        writer.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                          for r in test["per_class"]])
    write_matrix(run_dir / "test_confusion.csv", cm, classes, int)
    write_matrix(run_dir / "test_confusion_normalized.csv", normalize_rows(cm), classes,
                 lambda v: "" if np.isnan(v) else round(float(v), 4))
    plot_confusion(resolve(cfg["outputs"]["figures"]) / f"{args.run}_confusion.png", cm, classes,
                   f"{args.run} – test (macro-F1 {100 * test['macro_f1']:.1f}%)")

    summary = {"run": args.run, "regime": ckpt["regime"], "color": color,
               "best_epoch": ckpt["epoch"], "val_macro_f1": round(ckpt["val_macro_f1"], 4),
               "test_accuracy": round(test["accuracy"], 4),
               "test_macro_f1": round(test["macro_f1"], 4),
               "test_per_class_accuracy": {r["class"]: round(r["accuracy"], 4) for r in test["per_class"]},
               "test_per_class_f1": {r["class"]: round(r["f1"], 4) for r in test["per_class"]}}

    print(f"\n[{args.run}] TEST ({test['n_images']} images)")
    print(f"{'class':10s} {'n':>4s} {'accuracy':>9s} {'precision':>10s} {'F1':>6s}")
    for r in test["per_class"]:
        print(f"{r['class']:10s} {r['support']:4d} {100 * r['accuracy']:8.1f}% "
              f"{100 * r['precision']:9.1f}% {100 * r['f1']:5.1f}%")
    print(f"overall accuracy {100 * test['accuracy']:.1f}%   macro-F1 {100 * test['macro_f1']:.1f}%")
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(" " * 10 + "".join(f"{c[:8]:>9s}" for c in classes))
    for name, row in zip(classes, cm):
        print(f"{name:10s}" + "".join(f"{v:9d}" for v in row))

    # Holdout: leave-one-dataset-out check.
    if "holdout" in results:
        hold_rows = [p for p in predictions if p["set"] == "holdout"]
        for source in sorted({p["source"] for p in hold_rows}):
            preds = [p for p in hold_rows if p["source"] == source]
            truth = preds[0]["true"]
            acc = sum(p["predicted"] == truth for p in preds) / len(preds)
            dist = Counter(p["predicted"] for p in preds)
            summary.setdefault("holdout", {})[source] = {
                "true_class": truth, "n_images": len(preds), "accuracy": round(acc, 4),
                "predicted_as": dict(dist.most_common())}
            print(f"\nHOLDOUT {source} ({truth}, {len(preds)} images, never trained on): "
                  f"{100 * acc:.1f}% classified as {truth}; predicted as {dict(dist.most_common())}")

    with open(run_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "source", "set", "true", "predicted"])
        writer.writeheader()
        writer.writerows(predictions)
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults -> {run_dir}")


if __name__ == "__main__":
    main()
