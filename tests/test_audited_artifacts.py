import json
import py_compile
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
SCRIPTS_DIR = REPO_ROOT / "scripts"
PAPER_PATH = REPO_ROOT / "ieee_conference_paper_latex.txt"

EXPECTED_MODELS = {
    "Majority_Baseline",
    "Logistic_Regression",
    "Random_Forest",
    "XGBoost_30s",
    "XGBoost_3s",
    "AcousticRatio_MLP",
    "CNN",
    "CRNN",
    "Prob_Averaging",
    "Base_Stacking",
    "Augmented_Stacking",
    "Base_Stacking_OOF",
    "Augmented_Stacking_OOF",
}


class TestAuditedPipelineArtifacts(unittest.TestCase):
    def test_dataset_cleaning_and_split_integrity(self):
        cleaning = json.loads((RESULTS_DIR / "dataset_cleaning.json").read_text(encoding="utf-8"))
        self.assertEqual(cleaning["total_audio_files_scanned"], 999)
        self.assertEqual(cleaning["cleaned_track_count"], 984)

        split_data = json.loads((RESULTS_DIR / "split.json").read_text(encoding="utf-8"))
        self.assertEqual(split_data["track_counts"]["train"], 688)
        self.assertEqual(split_data["track_counts"]["val"], 148)
        self.assertEqual(split_data["track_counts"]["test"], 148)
        self.assertEqual(split_data["track_counts"]["total"], 984)

        train = set(split_data["train_tracks"])
        val = set(split_data["val_tracks"])
        test = set(split_data["test_tracks"])
        self.assertEqual(len(train), 688)
        self.assertEqual(len(val), 148)
        self.assertEqual(len(test), 148)
        self.assertEqual(len(train & val), 0)
        self.assertEqual(len(train & test), 0)
        self.assertEqual(len(val & test), 0)

    def test_summary_contains_all_13_models(self):
        summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["seeds"], [42, 43, 44])
        self.assertEqual(summary["test_set_size"], 148)
        self.assertEqual(set(summary["models"].keys()), EXPECTED_MODELS)
        for name, entry in summary["models"].items():
            self.assertEqual(entry["n_seeds"], 3, f"Expected 3 seeds for {name}")
            self.assertEqual(
                set(entry["per_seed"].keys()),
                {"seed_42", "seed_43", "seed_44"},
                f"Missing per-seed entries for {name}",
            )

    def test_latex_inputs_and_macros_resolve(self):
        raw_paper = PAPER_PATH.read_text(encoding="utf-8")
        paper_lines = [re.sub(r"(?<!\\)%.*", "", line) for line in raw_paper.splitlines()]
        paper_text = "\n".join(paper_lines)
        numbers_text = (RESULTS_DIR / "numbers.tex").read_text(encoding="utf-8")

        defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers_text))
        self.assertGreater(len(defined_macros), 400)

        for rel_path in re.findall(r"\\input\{([^}]+)\}", paper_text):
            self.assertTrue((REPO_ROOT / rel_path).is_file(), f"Missing \\input file: {rel_path}")

        for rel_path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", paper_text):
            self.assertTrue((REPO_ROOT / rel_path).is_file(), f"Missing figure: {rel_path}")

        used_number_macros = set(
            re.findall(
                r"\\((?:num|pct|acc|fOne|pHolm|ci|oof|roar|split|epochs|cnn|crnn|mlp|xgb|rf|lr)[A-Za-z]+)\b",
                paper_text,
            )
        )
        missing = sorted(used_number_macros - defined_macros)
        self.assertEqual(missing, [], f"Undefined numeric macros in manuscript: {missing}")

    def test_scripts_exist_and_compile(self):
        for name in ("run_all.py", "run_pre_phase4_checks.py", "make_tables.py"):
            script_path = SCRIPTS_DIR / name
            self.assertTrue(script_path.is_file(), f"Missing organized script: {script_path}")
            py_compile.compile(str(script_path), doraise=True)


if __name__ == "__main__":
    unittest.main()
