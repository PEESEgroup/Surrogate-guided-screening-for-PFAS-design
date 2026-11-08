from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x=None, **k):
        return x if x is not None else iter(())

RDLogger.DisableLog("rdApp.*")

DATA_CSV = "data/CMC/surfpro_train.csv"
MODEL_PT = "data/CMC/cmc_gcn.pt"
BEST_JSON = "data/CMC/cmc_gcn_best_config.json"
SEED = 42
TEMP_WINDOW = (20.0, 27.0)          # keep near-room-temperature CMCs; blanks assumed 25 C

# training schedule
LR, WEIGHT_DECAY, BATCH = 3e-3, 1e-5, 16
MAX_EPOCHS, PATIENCE = 300, 30

# default architecture (overridden by the sweep winner if present)
CONFIG = {"gcn_hidden": [256, 256, 256], "fc_hidden": [256, 128], "dropout": 0.1}

# architectures compared in `sweep`
GRID = [
    {"gcn_hidden": [128, 128], "fc_hidden": [128], "dropout": 0.0},
    {"gcn_hidden": [256, 256], "fc_hidden": [256], "dropout": 0.1},
    {"gcn_hidden": [256, 256, 256], "fc_hidden": [256, 128], "dropout": 0.1},
    {"gcn_hidden": [512, 256], "fc_hidden": [256], "dropout": 0.1},
    {"gcn_hidden": [256, 256, 256, 256], "fc_hidden": [256, 128], "dropout": 0.2},
    {"gcn_hidden": [512, 256, 256], "fc_hidden": [256, 128], "dropout": 0.2},
]

_HYBS = [Chem.HybridizationType.S, Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
         Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]


def _onehot(value, choices, unknown=False):
    vec = [int(value == c) for c in choices]
    if unknown:
        vec.append(int(value not in choices))
    return vec


def _atom_features(atom, vocab):
    return (_onehot(atom.GetSymbol(), vocab, unknown=True)
            + _onehot(atom.GetDegree(), list(range(7)))
            + _onehot(atom.GetTotalNumHs(), list(range(5)))
            + _onehot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + [int(atom.GetIsAromatic()), int(atom.IsInRing())]
            + _onehot(atom.GetHybridization(), _HYBS))


def _graph(smiles, vocab):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = np.array([_atom_features(a, vocab) for a in mol.GetAtoms()], dtype=np.float32)
    n = mol.GetNumAtoms()
    a = np.eye(n, dtype=np.float32)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        a[i, j] = a[j, i] = 1.0
    d = a.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-8))
    return x, dinv[:, None] * a * dinv[None, :]


def _build_vocab(smiles_list):
    seen = set()
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m:
            seen.update(a.GetSymbol() for a in m.GetAtoms())
    return sorted(seen)


class GCN(nn.Module):
    def __init__(self, in_dim, gcn_hidden, fc_hidden, dropout):
        super().__init__()
        self.gcn = nn.ModuleList(); self.gcn_bn = nn.ModuleList()
        d = in_dim
        for h in gcn_hidden:
            self.gcn.append(nn.Linear(d, h)); self.gcn_bn.append(nn.BatchNorm1d(h)); d = h
        self.fc = nn.ModuleList(); self.fc_bn = nn.ModuleList()
        for h in fc_hidden:
            self.fc.append(nn.Linear(d, h)); self.fc_bn.append(nn.BatchNorm1d(h)); d = h
        self.head = nn.Linear(d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, a_block, pool):
        h = x
        for lin, bn in zip(self.gcn, self.gcn_bn):
            h = self.drop(torch.relu(bn(a_block @ lin(h))))
        g = pool @ h
        for lin, bn in zip(self.fc, self.fc_bn):
            g = self.drop(torch.relu(bn(lin(g))))
        return self.head(g).squeeze(-1)


def _collate(graphs, device):
    xs = [torch.from_numpy(g[0]) for g in graphs]
    ahs = [torch.from_numpy(g[1]) for g in graphs]
    x = torch.cat(xs, 0).to(device)
    a_block = torch.block_diag(*ahs).to(device)
    pool = torch.zeros(len(graphs), x.shape[0], device=device)
    off = 0
    for gi, xi in enumerate(xs):
        n = xi.shape[0]; pool[gi, off:off + n] = 1.0 / n; off += n
    return x, a_block, pool


def _load():
    rows = []
    for r in csv.DictReader(open(DATA_CSV)):
        smi, pc = r.get("SMILES"), r.get("pCMC")
        if not smi or not pc:
            continue
        t = r.get("temp", "").strip()
        try:
            temp = float(t) if t else 25.0
        except ValueError:
            temp = 25.0
        if not (TEMP_WINDOW[0] <= temp <= TEMP_WINDOW[1]):
            continue
        try:
            rows.append({"smiles": smi, "pcmc": float(pc), "fold": int(r["fold"])})
        except (TypeError, ValueError):
            continue
    return rows


def _prepare(rows, vocab):
    out = []
    for r in rows:
        g = _graph(r["smiles"], vocab)
        if g is not None:
            out.append({**r, "graph": g})
    return out


def _run_epoch(model, data, ym, ys, device, opt=None):
    train = opt is not None
    model.train(train)
    order = np.random.permutation(len(data)) if train else np.arange(len(data))
    sq = ab = 0.0; n = 0
    for s in range(0, len(data), BATCH):
        idx = order[s:s + BATCH]
        if train and len(idx) < 2:          # batch-norm needs >=2
            continue
        batch = [data[i] for i in idx]
        x, a_block, pool = _collate([b["graph"] for b in batch], device)
        y = torch.tensor([(b["pcmc"] - ym) / ys for b in batch], dtype=torch.float32, device=device)
        with torch.set_grad_enabled(train):
            pred = model(x, a_block, pool)
            loss = ((pred - y) ** 2).mean()
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        p = pred.detach().cpu().numpy() * ys + ym
        t = np.array([b["pcmc"] for b in batch])
        sq += float(((p - t) ** 2).sum()); ab += float(np.abs(p - t).sum()); n += len(batch)
    return (sq / n) ** 0.5, ab / n


def _fit(train_data, val_data, in_dim, cfg, device, desc=""):
    torch.manual_seed(SEED)
    model = GCN(in_dim, cfg["gcn_hidden"], cfg["fc_hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    ym = float(np.mean([r["pcmc"] for r in train_data]))
    ys = float(np.std([r["pcmc"] for r in train_data]) or 1.0)
    best, best_state, bad = float("inf"), None, 0
    pbar = tqdm(range(MAX_EPOCHS), desc=desc, leave=False)
    for _ in pbar:
        tr, _ = _run_epoch(model, train_data, ym, ys, device, opt)
        vr, _ = _run_epoch(model, val_data, ym, ys, device)
        sched.step(vr)
        if vr < best - 1e-4:
            best, best_state, bad = vr, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
        if hasattr(pbar, "set_postfix"):
            pbar.set_postfix(train=f"{tr:.3f}", val=f"{vr:.3f}", best=f"{best:.3f}", p=f"{bad}/{PATIENCE}")
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, ym, ys, best


def _cv(data, in_dim, cfg, device, folds, label=""):
    rmses, maes = [], []
    for k in tqdm(folds, desc=f"CV {label}".strip()):
        inner = folds[(folds.index(k) + 1) % len(folds)]
        tr = [r for r in data if r["fold"] not in (k, inner)]
        iv = [r for r in data if r["fold"] == inner]
        va = [r for r in data if r["fold"] == k]
        model, ym, ys, _ = _fit(tr, iv, in_dim, cfg, device, desc=f"fold {k}")
        rmse, mae = _run_epoch(model, va, ym, ys, device)
        rmses.append(rmse); maes.append(mae)
        print(f"  fold {k}: n={len(va):4d}  RMSE={rmse:.3f}  MAE={mae:.3f}")
    return float(np.mean(rmses)), float(np.std(rmses)), float(np.mean(maes))


def _setup():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = _load()
    vocab = _build_vocab([r["smiles"] for r in rows])
    data = _prepare(rows, vocab)
    in_dim = data[0]["graph"][0].shape[1]
    print(f"{len(data)} surfactants ({TEMP_WINDOW[0]:.0f}-{TEMP_WINDOW[1]:.0f} C), "
          f"{len(vocab)} elements, {in_dim} atom features, device {device}")
    return data, vocab, in_dim, device


def sweep():
    data, vocab, in_dim, device = _setup()
    folds = sorted({r["fold"] for r in data})[:4]          # 4-fold for ranking speed
    results = []
    for ci, cfg in enumerate(GRID):
        print(f"\n[{ci + 1}/{len(GRID)}] {cfg}")
        mean, sd, mae = _cv(data, in_dim, {**CONFIG, **cfg}, device, folds, label=f"cfg{ci}")
        results.append((mean, sd, mae, cfg)); print(f"  -> RMSE {mean:.3f} +/- {sd:.3f}")
    results.sort(key=lambda r: r[0])
    print("\nranking (best first):")
    for mean, sd, mae, cfg in results:
        print(f"  RMSE {mean:.3f} +/- {sd:.3f}  MAE {mae:.3f}  {cfg}")
    best = results[0][3]
    Path(BEST_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(BEST_JSON).write_text(json.dumps({**CONFIG, **best}))
    print(f"\nbest config saved to {BEST_JSON}; now run: python -m pfas_al.workflows.cmc_gcn train")


def train():
    data, vocab, in_dim, device = _setup()
    cfg = json.loads(Path(BEST_JSON).read_text()) if Path(BEST_JSON).exists() else CONFIG
    print(f"config: {cfg}")
    folds = sorted({r["fold"] for r in data})
    mean, sd, mae = _cv(data, in_dim, cfg, device, folds)
    print(f"\n{len(folds)}-fold CV: RMSE {mean:.3f} +/- {sd:.3f}, MAE {mae:.3f} (pCMC units)")
    hold = folds[-1]
    model, ym, ys, _ = _fit([r for r in data if r["fold"] != hold],
                            [r for r in data if r["fold"] == hold], in_dim, cfg, device, desc="final")
    torch.save({"state": model.state_dict(), "vocab": vocab, "in_dim": in_dim,
                "cfg": cfg, "y_mean": ym, "y_std": ys, "cv_rmse": mean}, MODEL_PT)
    print(f"final model saved to {MODEL_PT}")


def predict(leads_csv):
    device = torch.device("cpu")
    ckpt = torch.load(MODEL_PT, map_location=device)
    model = GCN(ckpt["in_dim"], ckpt["cfg"]["gcn_hidden"], ckpt["cfg"]["fc_hidden"],
                ckpt["cfg"]["dropout"]).to(device)
    model.load_state_dict(ckpt["state"]); model.eval()
    vocab, ym, ys = ckpt["vocab"], ckpt["y_mean"], ckpt["y_std"]
    print(f"model CV RMSE {ckpt.get('cv_rmse', float('nan')):.3f} log units\n")

    rows = list(csv.DictReader(open(leads_csv)))
    col = next((c for c in ("molecule", "SMILES", "smiles", "canonical_smiles") if c in rows[0]), None)
    out = []
    print(f"{'SMILES':50s} {'pCMC':>6} {'CMC (mol/L)':>12}")
    for r in rows:
        g = _graph(r[col], vocab)
        if g is None:
            print(f"{r[col][:50]:50s}  [parse failed]"); continue
        x, a_block, pool = _collate([g], device)
        with torch.no_grad():
            pcmc = float(model(x, a_block, pool).item() * ys + ym)
        cmc = 10 ** (-pcmc)
        out.append({"smiles": r[col], "pCMC": round(pcmc, 3), "CMC_mol_per_L": f"{cmc:.3e}"})
        print(f"{r[col][:50]:50s} {pcmc:>6.2f} {cmc:>12.3e}")
    dst = Path(leads_csv).with_name("cmc_predictions.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["smiles", "pCMC", "CMC_mol_per_L"])
        w.writeheader(); w.writerows(out)
    print(f"\nwritten to {dst}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "train"
    if stage == "predict":
        predict(sys.argv[2])
    elif stage == "sweep":
        sweep()
    else:
        train()