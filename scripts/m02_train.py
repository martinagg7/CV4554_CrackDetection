"""Material step 02: train the ResNet-18 material classifier.

Two regimes are compared:
  --regime head      only the new last layer is trained (backbone frozen)
  --regime finetune  the whole network is trained
Images are converted to grayscale (--color gray, default) so colour cannot be
used as a shortcut (several sources are grayscale-only). --color rgb exists
but is not part of the planned experiments.

Each epoch sees `train.samples_per_epoch` images drawn with the same
probability per class. The best epoch by validation macro-F1 is kept
(early stopping).

Outputs:
  models/material/<run>/best.pt                weights (not versioned)
  results/material/runs/<run>/history.csv      loss / accuracy / macro-F1 per epoch
  results/material/runs/<run>/run_config.json  settings of the run
Run name: <regime>_<color>, e.g. finetune_gray.
"""

import argparse
import csv
import json
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from crackseg.config import load_config, resolve
from crackseg.data import read_sample_list
from crackseg.material.data import MaterialDataset, balanced_sampler, build_transforms
from crackseg.material.metrics import confusion_matrix, summarize
from crackseg.material.model import build_model, param_groups, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/material.yaml")
    parser.add_argument("--regime", choices=["head", "finetune"], required=True)
    parser.add_argument("--color", choices=["gray", "rgb"], default="gray")
    parser.add_argument("--epochs", type=int, default=None, help="Override config")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Stop each epoch after N batches (quick code check)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg, rcfg = cfg["train"], cfg["train"][args.regime]
    run = f"{args.regime}_{args.color}"
    epochs = args.epochs or rcfg["epochs"]
    seed = cfg["split"]["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    classes = list(cfg["classes"])
    rows = read_sample_list(resolve(cfg["outputs"]["split_csv"]))
    train_rows = [r for r in rows if r["set"] == "train"]
    val_rows = [r for r in rows if r["set"] == "val"]
    root, crop = resolve(cfg["data_root"]), cfg["image"]["crop"]

    train_ds = MaterialDataset(train_rows, root, classes, build_transforms(True, crop), args.color)
    val_ds = MaterialDataset(val_rows, root, classes, build_transforms(False, crop), args.color)
    loader_kw = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"],
                     pin_memory=device.type == "cuda", persistent_workers=tcfg["num_workers"] > 0)
    train_dl = DataLoader(train_ds, sampler=balanced_sampler(train_rows, tcfg["samples_per_epoch"], seed),
                          **loader_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(len(classes), args.regime).to(device)
    optimizer = torch.optim.AdamW(
        param_groups(model, args.regime, rcfg["lr"], rcfg.get("head_lr_factor", 1.0)),
        weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    weights_dir = resolve(cfg["outputs"]["weights_dir"]) / run
    run_dir = resolve(cfg["outputs"]["runs_dir"]) / run
    weights_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"run": run, "regime": args.regime, "color": args.color, "epochs": epochs,
                   "classes": classes, "n_train": len(train_rows), "n_val": len(val_rows),
                   "train": tcfg, "split": cfg["split"], "device": str(device)}, f, indent=2)

    print(f"[{run}] device={device} train={len(train_rows)} val={len(val_rows)} "
          f"epochs={epochs} trainable params="
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    history, best_f1, stale = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        # Frozen backbone: keep BatchNorm statistics fixed (eval mode).
        model.train(args.regime == "finetune")
        total_loss, n_seen = 0.0, 0
        for b, (x, y) in enumerate(train_dl):
            if args.max_batches and b >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)
            n_seen += len(y)
        scheduler.step()

        y_true, y_pred = predict(model, val_dl, device)
        val = summarize(confusion_matrix(y_true, y_pred, len(classes)), classes)
        row = {"epoch": epoch, "train_loss": round(total_loss / max(n_seen, 1), 4),
               "val_accuracy": round(val["accuracy"], 4), "val_macro_f1": round(val["macro_f1"], 4),
               "seconds": round(time.perf_counter() - start, 1)}
        history.append(row)
        improved = val["macro_f1"] > best_f1
        if improved:
            best_f1, stale = val["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "color": args.color, "crop": crop, "regime": args.regime,
                        "epoch": epoch, "val_macro_f1": val["macro_f1"]},
                       weights_dir / "best.pt")
        else:
            stale += 1
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.3f}  val acc {100 * row['val_accuracy']:.1f}  "
              f"val macroF1 {100 * row['val_macro_f1']:.1f}  {row['seconds']:.0f}s" + ("  *" if improved else ""))
        if stale >= tcfg["patience"]:
            print(f"Early stopping: no improvement in {stale} epochs")
            break

    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Best val macro-F1 {100 * best_f1:.1f} -> {weights_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
