"""Model, split and label provenance for the SI (part 1: no forward pass needed).

Outputs
-------
M1  parameter census: every tensor in the cycle-0 checkpoint, shape, count,
    and whether it belongs to the encoder or the readout
M2  what actually changed between consecutive rounds, per tensor, per seed
    -- this is the empirical test of "readout only, encoder frozen"
M3  split sizes (train / valid / test) and the AL labels added per round
M4  one row per checkpoint file found, with its parameter total
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULTS = {
    "AL_ROUNDS_DIR": "data/al_rounds",
    "PRETRAINED_DIR": "data/pretrained_checkpoints",
    "OUTPUT_DIR": "data/ablation_studies/model_details",
    "CHECKPOINT_GLOB": "*.pt",
    "ROUNDS": range(1, 11),
    # a tensor counts as changed if it moves by more than this in max-abs terms
    "CHANGE_TOL": 1e-8,
    # substrings marking a parameter as belonging to the readout head
    "READOUT_KEYS": ("readout", "head", "out_lin", "predict", "mlp_out", "fc_out"),
    # explicit {checkpoint stem: ensemble member} overrides; otherwise the
    # trailing integer in the filename is used, and a stem with no digit is
    # treated as member 1 (e.g. bde_pretrained <-> bde_finetuned_1)
    "SEED_MAP": {},
    "DEFAULT_SEED_INDEX": 1,
    "SAVE": True,
}


# --------------------------------------------------------------------------- #
# checkpoint loading
# --------------------------------------------------------------------------- #


def load_state_dict(path: Path) -> dict:
    """State dict from a checkpoint, whatever wrapper it was saved in."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        if all(torch.is_tensor(v) for v in obj.values()):
            return obj
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise TypeError(f"{path}: cannot find a state dict in a {type(obj).__name__}")


def load_extras(path: Path) -> dict:
    """Any non-tensor payload saved alongside the weights (hyperparameters)."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        return {}
    return {
        k: v for k, v in obj.items()
        if not torch.is_tensor(v) and not isinstance(v, dict)
    }


def find_checkpoints(cfg: dict) -> pd.DataFrame:
    """Every checkpoint under the pretrained dir and each round's checkpoints/."""
    rows = []
    pre = Path(cfg["PRETRAINED_DIR"])
    if pre.exists():
        for f in sorted(pre.glob(cfg["CHECKPOINT_GLOB"])):
            rows.append({"round": 0, "seed": f.stem,
                         "member": seed_key(f.stem, cfg), "path": f})
    base = Path(cfg["AL_ROUNDS_DIR"])
    for r in cfg["ROUNDS"]:
        d = base / f"round_{r:02d}" / "checkpoints"
        if not d.exists():
            continue
        for f in sorted(d.glob(cfg["CHECKPOINT_GLOB"])):
            rows.append({"round": r, "seed": f.stem,
                         "member": seed_key(f.stem, cfg), "path": f})
    return pd.DataFrame(rows)


def seed_key(stem: str, cfg: dict) -> str:
    """Which ensemble member a checkpoint file belongs to.

    Pretrained and finetuned files are named differently, so pairing them by
    filename would skip the round 0 -> round 1 transition entirely. The member
    is taken from the trailing integer, with a digitless stem treated as
    member DEFAULT_SEED_INDEX.
    """
    if stem in cfg["SEED_MAP"]:
        return str(cfg["SEED_MAP"][stem])
    m = re.search(r"(\d+)\s*$", stem)
    return m.group(1) if m else str(cfg["DEFAULT_SEED_INDEX"])


def is_readout(name: str, cfg: dict) -> bool:
    lowered = name.lower()
    return any(k in lowered for k in cfg["READOUT_KEYS"])


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #


def parameter_census(path: Path, cfg: dict) -> pd.DataFrame:
    sd = load_state_dict(path)
    rows = []
    for name, tensor in sd.items():
        if not torch.is_tensor(tensor):
            continue
        rows.append(
            {
                "parameter": name,
                "shape": tuple(tensor.shape),
                "n_elements": int(tensor.numel()),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "block": "readout" if is_readout(name, cfg) else "encoder",
            }
        )
    return pd.DataFrame(rows)


def change_matrix(ckpts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per tensor, per seed: does it differ between consecutive rounds?"""
    rows = []
    for seed, group in ckpts.groupby("member"):
        group = group.sort_values("round")
        prev_round, prev_sd, prev_name = None, None, None
        for _, row in group.iterrows():
            try:
                sd = load_state_dict(row["path"])
            except Exception as exc:
                warnings.warn(f"{row['path']}: {exc}")
                continue
            if prev_sd is not None:
                shared = [k for k in sd if k in prev_sd and torch.is_tensor(sd[k])]
                for name in shared:
                    a, b = prev_sd[name].float(), sd[name].float()
                    if a.shape != b.shape:
                        delta = float("nan")
                    else:
                        delta = float((b - a).abs().max())
                    rows.append(
                        {
                            "member": seed,
                            "from_file": prev_name,
                            "to_file": row["seed"],
                            "from_round": prev_round,
                            "to_round": row["round"],
                            "parameter": name,
                            "block": "readout" if is_readout(name, cfg) else "encoder",
                            "max_abs_change": delta,
                            "changed": bool(delta > cfg["CHANGE_TOL"])
                            if delta == delta else None,
                        }
                    )
            prev_round, prev_sd, prev_name = row["round"], sd, row["seed"]
    return pd.DataFrame(rows)


def labels_per_round(cfg: dict) -> pd.DataFrame:
    """Rows in each round's labels.csv and selection.csv, as stored."""
    base = Path(cfg["AL_ROUNDS_DIR"])
    rows = []
    for r in cfg["ROUNDS"]:
        d = base / f"round_{r:02d}"
        entry = {"round": r}
        for name in ("selection.csv", "labels.csv", "pool.csv"):
            f = d / name
            if f.exists():
                try:
                    entry[f"n_{name.split('.')[0]}"] = len(pd.read_csv(f))
                except Exception as exc:
                    warnings.warn(f"{f}: {exc}")
            else:
                entry[f"n_{name.split('.')[0]}"] = np.nan
        f = d / "labels.csv"
        if f.exists():
            lab = pd.read_csv(f)
            bde = next((c for c in lab.columns
                        if "dft" in c.lower() and "bde" in c.lower()), None)
            entry["n_labels_with_dft"] = (
                int(lab[bde].notna().sum()) if bde else np.nan
            )
            entry["labels_bde_column"] = bde
        rows.append(entry)
    out = pd.DataFrame(rows)
    if "n_labels" in out:
        out["cumulative_labels"] = out["n_labels"].cumsum()
    return out


def hyperparameters(cfg: dict) -> pd.DataFrame:
    """Training settings read out of pfas_al.training, not transcribed.

    Defaults come from the finetune() signature; the optimizer, scheduler and
    loss are taken from the torch callables the module's source actually calls.
    Anything a caller overrides at run time is not visible here, so the table
    records the defaults and says so.
    """
    import ast
    import inspect

    from pfas_al import training

    rows = []
    sig = inspect.signature(training.finetune)
    for name, param in sig.parameters.items():
        if param.default is inspect.Parameter.empty:
            continue
        rows.append({"setting": name, "value": param.default,
                     "source": "training.finetune() default"})

    tree = ast.parse(inspect.getsource(training))
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            parts = []
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if isinstance(f, ast.Name):
                parts.append(f.id)
            if parts:
                calls.add(".".join(reversed(parts)))

    def pick(label):
        if label == "optimizer":
            return sorted(c for c in calls
                          if "torch.optim." in c and "lr_scheduler" not in c)
        if label == "scheduler":
            return sorted(c for c in calls if "lr_scheduler." in c)
        return sorted(c for c in calls if "loss" in c.split(".")[-1])

    for label in ("optimizer", "scheduler", "loss"):
        hits = pick(label)
        rows.append({"setting": label,
                     "value": ", ".join(hits) if hits else "not found",
                     "source": "call in pfas_al/training.py"})

    rows.append({"setting": "trainable parameters",
                 "value": "encoder.readout only (all others requires_grad=False)",
                 "source": "pfas_al/training.py"})

    out = pd.DataFrame(rows)
    print("\nhyperparameters:")
    print(out.to_string(index=False))
    return out


def split_audit(base, external, al_rounds=(), cfg=None):
    """Where every training row comes from, and what deduplication removes.

    Runs the real pfas_al.data functions, so the counts are the ones
    prepare_splits produces -- nothing here reimplements the split logic.
    """
    from pfas_al.data import deduplicate_fragments, normalize_fragments, prepare_splits

    columns = ["molecule", "fragment1", "fragment2", "bde"]
    cf = base.loc[base.bond_type.eq("C-F")]

    raw_train = cf.loc[cf["set"].eq("train"), columns]
    base_train = deduplicate_fragments(raw_train)

    additions = [normalize_fragments(f).dropna(subset=["bde"])[columns]
                 for f in al_rounds]
    n_added_raw = sum(len(a) for a in additions)

    train, valid, test = prepare_splits(base, external, al_rounds)

    rows = [
        {"stage": "base C-F train rows", "n": len(raw_train)},
        {"stage": "after fragment-pair dedup", "n": len(base_train)},
        {"stage": "AL label rows offered", "n": n_added_raw},
        {"stage": "final train", "n": len(train)},
        {"stage": "net AL rows kept", "n": len(train) - len(base_train)},
        {"stage": "AL rows dropped as duplicate pairs",
         "n": n_added_raw - (len(train) - len(base_train))},
        {"stage": "valid", "n": len(valid)},
        {"stage": "test", "n": len(test)},
    ]
    ledger = pd.DataFrame(rows)
    print(ledger.to_string(index=False))

    dropped = pd.DataFrame()
    if additions:
        added = pd.concat(additions, ignore_index=True)
        key = added.apply(
            lambda r: tuple(sorted((r.fragment1, r.fragment2))), axis=1
        )
        kept = set(train.apply(
            lambda r: tuple(sorted((r.fragment1, r.fragment2))), axis=1
        ))
        base_keys = set(base_train.apply(
            lambda r: tuple(sorted((r.fragment1, r.fragment2))), axis=1
        ))
        added = added.assign(
            pair_key=key,
            already_in_base=[k in base_keys for k in key],
            duplicate_within_al=key.duplicated(keep="first").to_numpy(),
            in_final_train=[k in kept for k in key],
        )
        dropped = added[added["already_in_base"] | added["duplicate_within_al"]]
        print(f"\nAL rows matching a base-train fragment pair: "
              f"{int(added['already_in_base'].sum())}")
        print(f"AL rows duplicating an earlier AL fragment pair: "
              f"{int(added['duplicate_within_al'].sum())}")
    cfg = {**DEFAULTS, **(cfg or {})}
    if cfg["SAVE"]:
        out_dir = Path(cfg["OUTPUT_DIR"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger.to_csv(out_dir / "M6_split_ledger.csv", index=False)
        if len(dropped):
            dropped.to_csv(out_dir / "M6_al_rows_dropped.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {"ledger": ledger, "al_rows": added if additions else pd.DataFrame(),
            "dropped": dropped}


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def run(*, train_df=None, valid_df=None, test_df=None, settings=None):
    cfg = dict(DEFAULTS)
    cfg.update(settings or {})
    out_dir = Path(cfg["OUTPUT_DIR"])

    ckpts = find_checkpoints(cfg)
    if ckpts.empty:
        raise FileNotFoundError(
            f"no checkpoints under {cfg['PRETRAINED_DIR']} or "
            f"{cfg['AL_ROUNDS_DIR']}/round_*/checkpoints"
        )
    print(f"checkpoints found: {len(ckpts)} across rounds "
          f"{sorted(ckpts['round'].unique())}")
    pairing = (ckpts.groupby("member")["seed"].unique()
               .apply(lambda v: " -> ".join(v)))
    print("ensemble members paired across rounds:")
    for member, chain in pairing.items():
        print(f"  member {member}: {chain}")
    unpaired = ckpts.groupby("member")["round"].nunique()
    if (unpaired < 2).any():
        warnings.warn(
            "these members appear in only one round, so no change can be "
            f"computed for them: {list(unpaired[unpaired < 2].index)}. "
            "Set SEED_MAP in settings to pair them explicitly."
        )

    # M1 parameter census from the earliest checkpoint
    first = ckpts.sort_values(["round", "seed"]).iloc[0]
    m1 = parameter_census(first["path"], cfg)
    print(f"\nparameter census from {first['path']}")
    totals = m1.groupby("block")["n_elements"].agg(["sum", "count"])
    print(totals.rename(columns={"sum": "parameters", "count": "tensors"}))
    print(f"total parameters: {int(m1['n_elements'].sum()):,}")

    extras = load_extras(first["path"])
    if extras:
        print(f"non-tensor payload in the checkpoint: {extras}")
    else:
        print("no hyperparameters stored in the checkpoint file itself; "
              "take them from pfas_al/training.py")

    # M4 per-file totals
    m4 = []
    for _, row in ckpts.iterrows():
        try:
            sd = load_state_dict(row["path"])
            n = sum(int(t.numel()) for t in sd.values() if torch.is_tensor(t))
        except Exception as exc:
            warnings.warn(f"{row['path']}: {exc}")
            n = np.nan
        m4.append({"round": row["round"], "seed": row["seed"],
                   "file": str(row["path"]), "n_parameters": n})
    m4 = pd.DataFrame(m4)

    # M2 what moved between rounds
    m2 = change_matrix(ckpts, cfg)
    if len(m2):
        summary = (m2.groupby("block")["changed"]
                   .agg(["sum", "count"])
                   .rename(columns={"sum": "tensors_changed",
                                    "count": "tensor_round_pairs"}))
        print("\nparameters that moved between consecutive rounds:")
        print(summary)
        spans = (m2.groupby(["from_round", "to_round"]).size()
                 .rename("comparisons").reset_index())
        print("transitions covered:")
        print(spans.to_string(index=False))
        enc = m2[m2["block"] == "encoder"]
        if len(enc):
            frozen = not bool(enc["changed"].any())
            print(f"encoder frozen across all rounds: {frozen} "
                  f"(largest encoder change "
                  f"{np.nanmax(enc['max_abs_change']):.3g})")

    # M5 hyperparameters
    try:
        m5 = hyperparameters(cfg)
    except Exception as exc:
        warnings.warn(f"hyperparameters not read from pfas_al.training: {exc}")
        m5 = pd.DataFrame()

    # M3 splits and labels
    m3 = labels_per_round(cfg)
    split_rows = []
    for name, df in (("train", train_df), ("valid", valid_df), ("test", test_df)):
        split_rows.append({"split": name,
                           "n_rows": len(df) if df is not None else np.nan})
    splits = pd.DataFrame(split_rows)
    if train_df is None:
        warnings.warn(
            "split sizes not reported: pass train_df/valid_df/test_df from "
            "finetuning.load_splits(...) to record them."
        )
    else:
        print("\nsplit sizes:")
        print(splits.to_string(index=False))
    print("\nAL labels per round:")
    print(m3.to_string(index=False))

    if cfg["SAVE"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        m1.to_csv(out_dir / "M1_parameter_census.csv", index=False)
        m2.to_csv(out_dir / "M2_parameter_changes_between_rounds.csv", index=False)
        m3.to_csv(out_dir / "M3_labels_per_round.csv", index=False)
        splits.to_csv(out_dir / "M3_split_sizes.csv", index=False)
        m4.to_csv(out_dir / "M4_checkpoint_inventory.csv", index=False)
        if len(m5):
            m5.to_csv(out_dir / "M5_hyperparameters.csv", index=False)
        print(f"\ntables written to {out_dir}")

    return {
        "parameter_census": m1,
        "parameter_changes": m2,
        "labels_per_round": m3,
        "split_sizes": splits,
        "checkpoints": m4,
        "hyperparameters": m5,
    }