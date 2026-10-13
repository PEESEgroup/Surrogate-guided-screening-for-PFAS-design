"""Kappa pairs (SI_figures_AL_for_PFAS.ipynb, cell 7)."""


def run(*, settings=None):
    settings = {} if settings is None else dict(settings)
    import os
    import pandas as pd
    from pfas_al.paths import ProjectPaths

    paths = settings.get("paths", ProjectPaths())
    AL_BASE_DIR = settings.get("AL_BASE_DIR", paths.root)
    ROUND = settings.get("ROUND", 10)
    ABLATION_DIR = settings.get(
        "ABLATION_DIR", os.path.join(paths.round_dir(ROUND), "kappa_ablation")
    )
    OUTPUT_DIR = settings.get("OUTPUT_DIR", os.path.join(ABLATION_DIR, "opt_jobs"))
    PAIRS_CSV = settings.get("PAIRS_CSV", os.path.join(ABLATION_DIR, "kappa_pairs.csv"))
    ABLATION_TABLES = settings.get(
        "ABLATION_TABLES",
        os.path.join(AL_BASE_DIR, "ablation_studies", "kappa_clustering"),
    )
    MEMBERSHIP_CSV = settings.get(
        "MEMBERSHIP_CSV", os.path.join(ABLATION_TABLES, "T3_molecule_membership.csv")
    )
    POOL_CACHE = settings.get(
        "POOL_CACHE", os.path.join(ABLATION_TABLES, f"pool_round_{ROUND}_predictions.csv.gz")
    )
    RUN_BATCH_DFT = settings.get("RUN_BATCH_DFT", paths.labels(ROUND))
    KAPPA_A, KAPPA_B = (0.0, 2.0)
    QUERY_PREFIX = settings.get("QUERY_PREFIX", "K0")
    NPROCS = settings.get("NPROCS", 12)
    PARENT_CHARGE = settings.get("PARENT_CHARGE", 0)
    PARENT_MULT = settings.get("PARENT_MULT", 1)
    FRAG_CHARGE = settings.get("FRAG_CHARGE", 0)
    FRAG_MULT = settings.get("FRAG_MULT", 2)
    NUM_CONF = settings.get("NUM_CONF", 10)
    SEED = settings.get("SEED", 42)
    OPT_TEMPLATE = settings.get(
        "OPT_TEMPLATE",
        "# PFAS active learning, kappa ablation (kappa = {kappa:g} arm, round {round_number})\n# Query ID: {query_id}\n# Species: {species}\n# Predicted weakest-bond BDE: {pred_bde:.4f} kcal/mol\n# Ensemble std: {pred_std:.4f} kcal/mol\n\n! r2SCAN-3c TightSCF Opt\n\n%pal nprocs {nprocs} end\n\n* xyzfile {charge} {mult} {xyz_file}\n",
    )
    from pfas_al.geometry import get_non_f_fragment
    from pfas_al.geometry import smiles_to_xyz

    def write_orca_job(job_dir, query_id, species, smiles, pred_bde, pred_std, charge, mult):
        xyz_content, error = smiles_to_xyz(
            smiles, label=f"{query_id}_{species}", num_conf=NUM_CONF, seed=SEED
        )
        if error:
            return (False, error)
        xyz_file = f"{query_id}_{species}.xyz"
        with open(os.path.join(job_dir, xyz_file), "w") as f:
            f.write(xyz_content)
        inp_text = OPT_TEMPLATE.format(
            query_id=query_id,
            species=species,
            kappa=KAPPA_A,
            round_number=ROUND,
            pred_bde=pred_bde,
            pred_std=pred_std,
            nprocs=NPROCS,
            charge=charge,
            mult=mult,
            xyz_file=xyz_file,
        )
        inp_file = f"{query_id}_{species}.inp"
        with open(os.path.join(job_dir, inp_file), "w") as f:
            f.write(inp_text)
        return (True, {"xyz_file": xyz_file, "inp_file": inp_file})

    def tag(kappa):
        return f"kappa={kappa:g}+kmeans"

    def build_pairs():
        membership = pd.read_csv(MEMBERSHIP_CSV)
        membership["tags"] = membership["setting"].str.split("; ")
        in_a = membership[membership["tags"].apply(lambda t: tag(KAPPA_A) in t)]
        in_b = membership[membership["tags"].apply(lambda t: tag(KAPPA_B) in t)]
        if in_a.empty or in_b.empty:
            raise ValueError(
                f"No molecules tagged '{tag(KAPPA_A)}' or '{tag(KAPPA_B)}' in {MEMBERSHIP_CSV}."
            )
        only_a = in_a[~in_a["molecule"].isin(set(in_b["molecule"]))]
        partner_of = dict(zip(in_b["cluster"], in_b["molecule"]))
        pool = pd.read_csv(POOL_CACHE).set_index("molecule")
        dft = pd.read_csv(RUN_BATCH_DFT) if os.path.exists(RUN_BATCH_DFT) else None
        dft_of = dict(zip(dft["molecule"], dft["dft_bde"])) if dft is not None else {}
        rows = []
        for position, (_, row) in enumerate(only_a.sort_values("min_bde_mean").iterrows()):
            cluster = row["cluster"]
            partner = partner_of.get(cluster)
            if partner is None:
                print(f"  no {tag(KAPPA_B)} molecule in cluster {cluster}; pair skipped")
                continue
            info = pool.loc[row["molecule"]]
            partner_info = pool.loc[partner]
            rows.append(
                {
                    "pair_id": f"P{position:02d}",
                    "query_id": f"{QUERY_PREFIX}_{position:03d}",
                    "cluster": cluster,
                    "molecule": row["molecule"],
                    "fragment_c": info["fragment_c"],
                    "fragment_f": info["fragment_f"],
                    "min_bde_mean": float(info["min_bde_mean"]),
                    "weakest_bond_std": float(info["weakest_bond_std"]),
                    "log_Ki": float(info["log_Ki"]),
                    "nCF": int(info["nCF"]),
                    "lcb_kappa0": float(info["min_bde_mean"]),
                    "lcb_kappa2": float(info["min_bde_mean"] - 2 * info["weakest_bond_std"]),
                    "partner_molecule": partner,
                    "partner_min_bde_mean": float(partner_info["min_bde_mean"]),
                    "partner_weakest_bond_std": float(partner_info["weakest_bond_std"]),
                    "partner_log_Ki": float(partner_info["log_Ki"]),
                    "partner_nCF": int(partner_info["nCF"]),
                    "partner_dft_bde": dft_of.get(partner, float("nan")),
                }
            )
        return pd.DataFrame(rows)

    def main():
        os.makedirs(ABLATION_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        pairs = build_pairs()
        pairs.to_csv(PAIRS_CSV, index=False)
        print(f"Pairs to evaluate: {len(pairs)}  (saved to {PAIRS_CSV})")
        missing_partner_dft = pairs["partner_dft_bde"].isna().sum()
        if missing_partner_dft:
            print(
                f"WARNING: {missing_partner_dft} partner molecules have no DFT value; those pairs cannot be compared afterwards."
            )
        print(
            pairs[
                [
                    "query_id",
                    "cluster",
                    "min_bde_mean",
                    "weakest_bond_std",
                    "partner_min_bde_mean",
                    "partner_dft_bde",
                ]
            ]
            .round(2)
            .to_string(index=False)
        )
        failures, manifest_rows = ([], [])
        for _, row in pairs.iterrows():
            query_id = row["query_id"]
            parent_smiles = row["molecule"]
            fragment1_smi = str(row["fragment_c"]).strip()
            fragment2_smi = str(row["fragment_f"]).strip()
            frag_smi = get_non_f_fragment(fragment1_smi, fragment2_smi)
            pred_bde = float(row["min_bde_mean"])
            pred_std = float(row["weakest_bond_std"])
            if frag_smi is None:
                failures.append(
                    {
                        "query_id": query_id,
                        "molecule": parent_smiles,
                        "fragment_c": fragment1_smi,
                        "fragment_f": fragment2_smi,
                        "reason": "Could not identify unique non-[F] fragment",
                    }
                )
                print(f"[FAIL] {query_id}: could not identify unique non-[F] fragment")
                continue
            job_dir = os.path.join(OUTPUT_DIR, query_id)
            os.makedirs(job_dir, exist_ok=True)
            ok_parent, parent_info = write_orca_job(
                job_dir=job_dir,
                query_id=query_id,
                species="parent",
                smiles=parent_smiles,
                pred_bde=pred_bde,
                pred_std=pred_std,
                charge=PARENT_CHARGE,
                mult=PARENT_MULT,
            )
            if not ok_parent:
                failures.append(
                    {
                        "query_id": query_id,
                        "molecule": parent_smiles,
                        "reason": f"Parent job failed: {parent_info}",
                    }
                )
                print(f"[FAIL] {query_id} parent: {parent_info}")
                continue
            ok_frag, frag_info = write_orca_job(
                job_dir=job_dir,
                query_id=query_id,
                species="frag",
                smiles=frag_smi,
                pred_bde=pred_bde,
                pred_std=pred_std,
                charge=FRAG_CHARGE,
                mult=FRAG_MULT,
            )
            if not ok_frag:
                failures.append(
                    {
                        "query_id": query_id,
                        "molecule": parent_smiles,
                        "fragment_c": fragment1_smi,
                        "fragment_f": fragment2_smi,
                        "reason": f"Fragment job failed: {frag_info}",
                    }
                )
                print(f"[FAIL] {query_id} frag: {frag_info}")
                continue
            manifest_rows.append(
                {
                    "query_id": query_id,
                    "pair_id": row["pair_id"],
                    "cluster": row["cluster"],
                    "job_dir": job_dir,
                    "molecule": parent_smiles,
                    "fragment_c": fragment1_smi,
                    "fragment_f": fragment2_smi,
                    "relaxed_fragment": frag_smi,
                    "pred_bde_mean": pred_bde,
                    "pred_bde_std": pred_std,
                    "partner_molecule": row["partner_molecule"],
                    "partner_dft_bde": row["partner_dft_bde"],
                    "parent_charge": PARENT_CHARGE,
                    "parent_mult": PARENT_MULT,
                    "frag_charge": FRAG_CHARGE,
                    "frag_mult": FRAG_MULT,
                    "parent_xyz": parent_info["xyz_file"],
                    "parent_inp": parent_info["inp_file"],
                    "frag_xyz": frag_info["xyz_file"],
                    "frag_inp": frag_info["inp_file"],
                }
            )
        manifest_df = pd.DataFrame(manifest_rows)
        manifest_path = os.path.join(OUTPUT_DIR, "job_manifest.csv")
        manifest_df.to_csv(manifest_path, index=False)
        print(f"\nDone: {len(manifest_rows)} succeeded, {len(failures)} failed")
        print(f"Manifest saved to: {manifest_path}")
        if failures:
            fail_path = os.path.join(OUTPUT_DIR, "embedding_failures.csv")
            pd.DataFrame(failures).to_csv(fail_path, index=False)
            print(f"Failures saved to: {fail_path}")
        print(
            f"\nNext: run the optimisations, copy the finished folders to\n  {os.path.join(ABLATION_DIR, 'opt_jobs_complete')}\nthen run stage 2."
        )

    main()
    return {}
