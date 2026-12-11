import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ..data import LABELS


def _amp(device):
    return device.type == "cuda"


def train_one_epoch(model, loader, optimizer, scheduler, criterion, scaler, device, max_steps=None, log_every=100):
    model.train()
    total, count, start = 0.0, 0, time.perf_counter()
    for step, (x, y, _) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=_amp(device)):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * len(x)
        count += len(x)
        if log_every and (step + 1) % log_every == 0:
            print(f"  lot {step + 1}/{len(loader)} – perte {total / count:.4f} – {count / (time.perf_counter() - start):.0f} img/s")
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, device, criterion=None, max_steps=None):
    model.eval()
    probs, targets, names, total, count = [], [], [], 0.0, 0
    for step, (x, y, n) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=_amp(device)):
            logits = model(x)
        if criterion is not None:
            total += criterion(logits.float(), y).item() * len(x)
            count += len(x)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets.append(y.cpu().numpy())
        names.extend(n)
    return np.concatenate(probs), np.concatenate(targets), names, (total / count if count else float("nan"))


def compute_auc(targets, probs):
    aucs = {}
    for i, label in enumerate(LABELS):
        t = targets[:, i]
        aucs[label] = roc_auc_score(t, probs[:, i]) if 0 < t.sum() < len(t) else float("nan")
    aucs["mean"] = float(np.nanmean([aucs[l] for l in LABELS]))
    return aucs


def _save(path, **state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, device):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return state


def fit(model, loaders, criterion, device, run_dir, epochs=8, lr=1e-4, weight_decay=1e-4, patience=3,
        max_steps=None, on_epoch_end=None):
    os.makedirs(run_dir, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = min(len(loaders["train"]), max_steps) if max_steps else len(loaders["train"])
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps,
                                                    pct_start=min(0.5, max(0.1, 3.0 / total_steps)), anneal_strategy="cos")
    scaler = torch.amp.GradScaler(device.type, enabled=_amp(device))
    history, best_auc, bad_epochs, start_epoch = [], -math.inf, 0, 0
    last_path, best_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")
    if os.path.exists(last_path):
        state = load_checkpoint(last_path, model, device)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_auc, bad_epochs, start_epoch = state["history"], state["best_auc"], state["bad_epochs"], state["epoch"] + 1
        print(f"Reprise à l'époque {start_epoch + 1} (meilleure AUC validation : {best_auc:.4f})")
    for epoch in range(start_epoch, epochs):
        if bad_epochs >= patience:
            print(f"Arrêt anticipé : pas d'amélioration depuis {patience} époques")
            break
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scheduler, criterion, scaler, device, max_steps)
        probs, targets, _, val_loss = evaluate(model, loaders["val"], device, criterion, max_steps)
        aucs = compute_auc(targets, probs)
        improved = aucs["mean"] > best_auc
        if improved:
            best_auc, bad_epochs = aucs["mean"], 0
            _save(best_path, model=model.state_dict(), epoch=epoch, val_auc=best_auc)
        else:
            bad_epochs += 1
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "val_auc": aucs["mean"],
                        "lr": scheduler.get_last_lr()[0], "minutes": (time.perf_counter() - t0) / 60,
                        **{f"auc_{l}": aucs[l] for l in LABELS}})
        _save(last_path, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
              scaler=scaler.state_dict(), history=history, best_auc=best_auc, bad_epochs=bad_epochs, epoch=epoch)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        print(f"Époque {epoch + 1}/{epochs} – perte train {train_loss:.4f} – perte val {val_loss:.4f} – "
              f"AUC val {aucs['mean']:.4f}{' (meilleure)' if improved else ''} – {history[-1]['minutes']:.1f} min")
        if on_epoch_end:
            on_epoch_end(epoch, improved)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"best_val_auc": best_auc, "epochs_done": len(history)}, f, indent=2)
    return pd.DataFrame(history)


def predict_dataframe(model, loader, device, max_steps=None):
    probs, targets, names, _ = evaluate(model, loader, device, max_steps=max_steps)
    df = pd.DataFrame(probs, columns=[f"p_{l}" for l in LABELS])
    df.insert(0, "image", names)
    for i, l in enumerate(LABELS):
        df[l] = targets[:, i].astype(int)
    return df, compute_auc(targets, probs)
