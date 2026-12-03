import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CSV_30S_PATH = REPO_ROOT / "Data" / "csv" / "features_30_sec.csv"
SPLIT_PATH = RESULTS_DIR / "split.json"
SEEDS = [42, 43, 44]
NOISE_FLOOR_SEEDS = [42, 43, 44, 45, 46]
N_RANDOM_PERMS = 5


def holm_adjust(p_values):
    """Apply Holm-Bonferroni step-down correction preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_values[idx] * (m - rank)
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def run_check_1_roar_noise_floor():
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    df30_raw = pd.read_csv(CSV_30S_PATH)
    base_57_cols = [c for c in df30_raw.columns if c not in ["filename", "length", "label"]]
    assert len(base_57_cols) == 57

    le = LabelEncoder()
    le.fit(sorted(split_data["per_class_counts"]["train"].keys()))

    df30_idx = df30_raw.set_index("filename")
    tr_fns = split_data["train_tracks"]
    te_fns = split_data["test_tracks"]

    X_tr = df30_idx.loc[tr_fns, base_57_cols].values
    X_te = df30_idx.loc[te_fns, base_57_cols].values
    y_tr = le.transform(df30_idx.loc[tr_fns, "label"].values)
    y_te = le.transform(df30_idx.loc[te_fns, "label"].values)

    ss = StandardScaler()
    X_tr_s = ss.fit_transform(X_tr)
    X_te_s = ss.transform(X_te)

    # 1a. Retrain XGBoost_30s at 0% deletion (exact same original feature order) with 5 random_states
    original_order_runs = {}
    for rs in NOISE_FLOOR_SEEDS:
        clf = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=rs,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cpu",
            n_jobs=4,
        )
        clf.fit(X_tr_s, y_tr)
        acc = float(accuracy_score(y_te, clf.predict(X_te_s)))
        original_order_runs[f"random_state_{rs}"] = acc

    orig_vals = list(original_order_runs.values())

    # 1b. Diagnostic: also test the same 5 random_states at 0% deletion on SHAP-ranked feature order (seed 42 train SHAP)
    sys.path.insert(0, str((REPO_ROOT / "src").resolve()))
    from faithfulness_eval import extract_mean_shap_importance, patch_shap_for_xgboost
    patch_shap_for_xgboost()

    base42 = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cpu",
        n_jobs=4,
    )
    base42.fit(X_tr_s, y_tr)
    explainer = shap.TreeExplainer(base42)
    shap_train = explainer.shap_values(X_tr_s)
    mean_shap = extract_mean_shap_importance(shap_train, X_tr_s.shape[1])
    shap_ranked_idx = np.argsort(mean_shap)[::-1]

    shap_order_runs = {}
    for rs in NOISE_FLOOR_SEEDS:
        clf = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=rs,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cpu",
            n_jobs=4,
        )
        clf.fit(X_tr_s[:, shap_ranked_idx], y_tr)
        acc = float(accuracy_score(y_te, clf.predict(X_te_s[:, shap_ranked_idx])))
        shap_order_runs[f"random_state_{rs}"] = acc

    shap_ord_vals = list(shap_order_runs.values())

    # 1c. Re-run random-ranking ROAR baseline with 5 permutations per seed (42, 43, 44)
    steps = list(range(0, 101, 10))
    n_features = X_tr_s.shape[1]
    majority_cls = int(np.bincount(y_tr).argmax())
    majority_acc = float(accuracy_score(y_te, np.full_like(y_te, majority_cls)))

    def eval_order(order_idx, run_seed):
        del_accs, ins_accs = [], []
        for s in steps:
            k = int(round((s / 100.0) * n_features))
            keep_del = order_idx[k:] if k < n_features else []
            if len(keep_del) == 0:
                del_accs.append(majority_acc)
            else:
                clf = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=run_seed,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    device="cpu",
                    n_jobs=4,
                )
                clf.fit(X_tr_s[:, keep_del], y_tr)
                del_accs.append(float(accuracy_score(y_te, clf.predict(X_te_s[:, keep_del]))))

            keep_ins = order_idx[:k] if k > 0 else []
            if len(keep_ins) == 0:
                ins_accs.append(majority_acc)
            else:
                clf = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.05,
                    random_state=run_seed,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    device="cpu",
                    n_jobs=4,
                )
                clf.fit(X_tr_s[:, keep_ins], y_tr)
                ins_accs.append(float(accuracy_score(y_te, clf.predict(X_te_s[:, keep_ins]))))
        return del_accs, ins_accs

    per_seed_random_5perm = {}
    all_del_runs = []
    all_ins_runs = []
    shap_del_per_seed = {}
    shap_ins_per_seed = {}

    for seed in SEEDS:
        with open(RESULTS_DIR / f"seed_{seed}" / "roar_results.json", "r", encoding="utf-8") as f:
            r_exist = json.load(f)
        shap_del_per_seed[f"seed_{seed}"] = r_exist["shap_deletion_accs"]
        shap_ins_per_seed[f"seed_{seed}"] = r_exist["shap_insertion_accs"]

        rng = np.random.RandomState(seed)
        seed_del_runs, seed_ins_runs = [], []
        for perm_i in range(N_RANDOM_PERMS):
            rand_order = rng.permutation(n_features)
            r_del, r_ins = eval_order(rand_order, seed + 100 + perm_i)
            seed_del_runs.append(r_del)
            seed_ins_runs.append(r_ins)
            all_del_runs.append(r_del)
            all_ins_runs.append(r_ins)

        per_seed_random_5perm[f"seed_{seed}"] = {
            "permutations": N_RANDOM_PERMS,
            "del_runs": seed_del_runs,
            "ins_runs": seed_ins_runs,
            "del_mean": np.mean(seed_del_runs, axis=0).tolist(),
            "del_std": np.std(seed_del_runs, axis=0, ddof=1).tolist(),
            "ins_mean": np.mean(seed_ins_runs, axis=0).tolist(),
            "ins_std": np.std(seed_ins_runs, axis=0, ddof=1).tolist(),
        }

    shap_del_arr = np.array(list(shap_del_per_seed.values()))
    shap_ins_arr = np.array(list(shap_ins_per_seed.values()))
    all_del_arr = np.array(all_del_runs)
    all_ins_arr = np.array(all_ins_runs)

    out = {
        "steps_pct": steps,
        "noise_floor_0pct_same_feature_order": {
            "random_states": NOISE_FLOOR_SEEDS,
            "per_random_state_acc": original_order_runs,
            "mean": float(np.mean(orig_vals)),
            "std": float(np.std(orig_vals, ddof=1)),
            "min": float(np.min(orig_vals)),
            "max": float(np.max(orig_vals)),
        },
        "diagnostic_0pct_shap_feature_order": {
            "random_states": NOISE_FLOOR_SEEDS,
            "per_random_state_acc": shap_order_runs,
            "mean": float(np.mean(shap_ord_vals)),
            "std": float(np.std(shap_ord_vals, ddof=1)),
            "min": float(np.min(shap_ord_vals)),
            "max": float(np.max(shap_ord_vals)),
        },
        "random_baseline_5perm_per_seed": per_seed_random_5perm,
        "aggregate_across_3_seeds": {
            "shap_deletion_mean": np.mean(shap_del_arr, axis=0).tolist(),
            "shap_deletion_std": np.std(shap_del_arr, axis=0, ddof=1).tolist(),
            "shap_insertion_mean": np.mean(shap_ins_arr, axis=0).tolist(),
            "shap_insertion_std": np.std(shap_ins_arr, axis=0, ddof=1).tolist(),
            "random_15runs_deletion_mean": np.mean(all_del_arr, axis=0).tolist(),
            "random_15runs_deletion_std": np.std(all_del_arr, axis=0, ddof=1).tolist(),
            "random_15runs_deletion_min": np.min(all_del_arr, axis=0).tolist(),
            "random_15runs_deletion_max": np.max(all_del_arr, axis=0).tolist(),
            "random_15runs_insertion_mean": np.mean(all_ins_arr, axis=0).tolist(),
            "random_15runs_insertion_std": np.std(all_ins_arr, axis=0, ddof=1).tolist(),
            "random_15runs_insertion_min": np.min(all_ins_arr, axis=0).tolist(),
            "random_15runs_insertion_max": np.max(all_ins_arr, axis=0).tolist(),
        },
    }

    with open(RESULTS_DIR / "roar_noise_floor.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved results/roar_noise_floor.json")
    print(f"0% same-order (5 random_states): mean={out['noise_floor_0pct_same_feature_order']['mean']*100:.2f}%, "
          f"min={out['noise_floor_0pct_same_feature_order']['min']*100:.2f}%, "
          f"max={out['noise_floor_0pct_same_feature_order']['max']*100:.2f}%")
    print(f"0% shap-order (5 random_states): mean={out['diagnostic_0pct_shap_feature_order']['mean']*100:.2f}%, "
          f"min={out['diagnostic_0pct_shap_feature_order']['min']*100:.2f}%, "
          f"max={out['diagnostic_0pct_shap_feature_order']['max']*100:.2f}%")
    print(f"0% random 15-run del: mean={out['aggregate_across_3_seeds']['random_15runs_deletion_mean'][0]*100:.2f}%, "
          f"min={out['aggregate_across_3_seeds']['random_15runs_deletion_min'][0]*100:.2f}%, "
          f"max={out['aggregate_across_3_seeds']['random_15runs_deletion_max'][0]*100:.2f}%")
    return out


def lookup_pair(pairs, m1, m2):
    k_fwd = f"{m1}__vs__{m2}"
    k_rev = f"{m2}__vs__{m1}"
    if k_fwd in pairs:
        e = pairs[k_fwd]
        return e["acc_1"], e["acc_2"], e["m1_only_correct_n10"], e["m2_only_correct_n01"], e["both_correct_n11"], e["both_wrong_n00"], e["exact_two_sided_p"]
    e = pairs[k_rev]
    return e["acc_2"], e["acc_1"], e["m2_only_correct_n01"], e["m1_only_correct_n10"], e["both_correct_n11"], e["both_wrong_n00"], e["exact_two_sided_p"]


def compute_holm_family(mcn_data, specs):
    per_seed_results = {}
    for seed in SEEDS:
        skey = f"seed_{seed}"
        pairs = mcn_data["mcnemar_all_pairs"][skey]
        raw_ps = []
        rows = []
        for comp_id, m1, m2 in specs:
            acc_1, acc_2, n10, n01, n11, n00, p_raw = lookup_pair(pairs, m1, m2)
            raw_ps.append(p_raw)
            rows.append({
                "comparison": comp_id,
                "model_1": m1,
                "model_2": m2,
                "acc_1": acc_1,
                "acc_2": acc_2,
                "m1_only_correct_n10": n10,
                "m2_only_correct_n01": n01,
                "both_correct_n11": n11,
                "both_wrong_n00": n00,
                "raw_p": p_raw,
            })

        adj_ps = holm_adjust(raw_ps)
        for i, row in enumerate(rows):
            row["holm_p"] = adj_ps[i]
            row["significant_holm_0_05"] = bool(adj_ps[i] < 0.05)

        per_seed_results[skey] = rows
    return per_seed_results


def run_check_2_3_4_mcnemar_holm():
    with open(RESULTS_DIR / "mcnemar_or_bootstrap.json", "r", encoding="utf-8") as f:
        mcn_data = json.load(f)
    with open(RESULTS_DIR / "summary.json", "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    # Verify saved probability files across results/
    saved_prob_files = [str(p) for p in sorted(RESULTS_DIR.rglob("*prob*.npz"))]
    saved_ckpt_files = [str(p) for p in sorted(RESULTS_DIR.rglob("*.pth"))] + [str(p) for p in sorted(RESULTS_DIR.rglob("*.pt"))]

    oof_specs = [
        ("Base_Stacking_OOF vs CNN", "Base_Stacking_OOF", "CNN"),
        ("Base_Stacking_OOF vs CRNN", "Base_Stacking_OOF", "CRNN"),
        ("Base_Stacking_OOF vs XGBoost_3s", "Base_Stacking_OOF", "XGBoost_3s"),
        ("Augmented_Stacking_OOF vs Base_Stacking_OOF", "Augmented_Stacking_OOF", "Base_Stacking_OOF"),
        ("CNN vs CRNN", "CNN", "CRNN"),
        ("Base_Stacking_OOF vs Prob_Averaging", "Base_Stacking_OOF", "Prob_Averaging"),
    ]
    valfit_specs = [
        ("Base_Stacking vs CNN", "Base_Stacking", "CNN"),
        ("Base_Stacking vs CRNN", "Base_Stacking", "CRNN"),
        ("Base_Stacking vs XGBoost_3s", "Base_Stacking", "XGBoost_3s"),
        ("Augmented_Stacking vs Base_Stacking", "Augmented_Stacking", "Base_Stacking"),
        ("CNN vs CRNN", "CNN", "CRNN"),
        ("Base_Stacking vs Prob_Averaging", "Base_Stacking", "Prob_Averaging"),
    ]

    oof_holm = compute_holm_family(mcn_data, oof_specs)
    valfit_holm = compute_holm_family(mcn_data, valfit_specs)

    oof_vs_valfit_diag = {}
    for seed in SEEDS:
        skey = f"seed_{seed}"
        acc_1, acc_2, n10, n01, n11, n00, p_raw = lookup_pair(
            mcn_data["mcnemar_all_pairs"][skey], "Base_Stacking_OOF", "Base_Stacking"
        )
        oof_vs_valfit_diag[skey] = {
            "acc_oof": acc_1, "acc_valfit": acc_2, "oof_only_n10": n10, "valfit_only_n01": n01, "raw_p": p_raw
        }

    out = {
        "check_2_bootstrap_documentation": {
            "pooled_bootstrap_95_ci_definition": (
                "Cluster-bootstrap across the n_test=148 GTZAN test tracks: for each track, "
                "binary correctness across seeds [42, 43, 44] is averaged per track, then 148 "
                "tracks are resampled with replacement n_bootstrap=2000 times (RandomState(42))."
            ),
            "per_seed_bootstrap_present_in_mcnemar_or_bootstrap_json": "per_seed_bootstrap_95_ci" in mcn_data,
            "per_seed_bootstrap_seeds": sorted(
                list(mcn_data.get("per_seed_bootstrap_95_ci", {}).get("Base_Stacking_OOF", {}).keys())
            ),
        },
        "check_3_probability_averaging_status": {
            "status": "COMPUTED",
            "prob_averaging_summary": summary_data.get("models", {}).get("Prob_Averaging", {}),
            "saved_prob_files_found": saved_prob_files,
            "saved_checkpoint_files_found": saved_ckpt_files,
        },
        "check_4_prespecified_mcnemar_holm_oof": {
            "planned_comparisons": 6,
            "evaluated_comparisons": 6,
            "correction_method": "Holm-Bonferroni step-down per seed across the m=6 pre-specified comparisons (OOF stacking)",
            "per_seed": oof_holm,
        },
        "check_4_prespecified_mcnemar_holm": {
            "planned_comparisons": 6,
            "evaluated_comparisons": 6,
            "correction_method": "Holm-Bonferroni step-down per seed across the m=6 pre-specified comparisons (ValFit stacking)",
            "per_seed": valfit_holm,
        },
        "diagnostic_oof_vs_valfit_stacking": oof_vs_valfit_diag,
    }

    with open(RESULTS_DIR / "mcnemar_holm.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved results/mcnemar_holm.json (OOF m=6 and ValFit m=6)")
    for label, res in [("OOF m=6", oof_holm), ("ValFit m=6", valfit_holm)]:
        print(f"=== {label} ===")
        for seed in SEEDS:
            print(f"  Seed {seed}:")
            for r in res[f"seed_{seed}"]:
                print(f"    {r['comparison']}: {r['m1_only_correct_n10']}:{r['m2_only_correct_n01']}, "
                      f"p={r['raw_p']:.6f}, p_holm={r['holm_p']:.6f}")
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--skip-roar", action="store_true")
    args = p.parse_args()
    if not args.skip_roar:
        run_check_1_roar_noise_floor()
    run_check_2_3_4_mcnemar_holm()
