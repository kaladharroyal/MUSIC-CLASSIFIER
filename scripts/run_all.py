"""
Reproducible, leakage-audited GTZAN Genre Classification Pipeline (Phase 3).

Implements all user-authorized fixes:
1. Cleaned GTZAN track list (excludes jazz.00054.wav, keeps 1 per within-genre
   MD5 duplicate pair, removes both files of cross-genre duplicate metal.00058/rock.00016).
2. Single stratified track-level 70/15/15 split (seed 42) shared by ALL models;
   3s segments inherit parent track split.
3. 7 hand-crafted acoustic ratio features (renamed cleanly).
4. Stacking meta-learner labeled explicitly as "meta-learner fit on validation set"
   (not OOF).
5. SHAP ranking computed on training set of tabular XGBoost (30s, max_depth=4);
   ROAR retraining uses max_depth=4 everywhere, evaluated on test vs random baseline.
6. Strict determinism seeds (random, numpy, torch, cuda, cudnn, DataLoader, sklearn, xgb).

Usage:
    python scripts/run_all.py --stage all      # Full pipeline (tabular + deep + stacking)
    python scripts/run_all.py --stage tabular  # Cleaning, split, hardware/config/params, tabular + ROAR
    python scripts/run_all.py --stage deep     # Spectrograms, CNN, CRNN, stacking, summary, McNemar
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import scipy
import scipy.stats
import seaborn as sns
import shap
import sklearn
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb


SEEDS = [42, 43, 44]
SPLIT_SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
AUDIO_DIR = REPO_ROOT / "Data" / "audio" / "genres_original"
CSV_30S_PATH = REPO_ROOT / "Data" / "csv" / "features_30_sec.csv"
CSV_3S_PATH = REPO_ROOT / "Data" / "csv" / "features_3_sec.csv"

HAND_CRAFTED_RATIO_NAMES = [
    "ratio_centroid_bandwidth",
    "ratio_rolloff_zcr",
    "ratio_inv_tempo_rms_var",
    "ratio_rms_bandwidth_var",
    "ratio_mfcc2_var_chroma",
    "ratio_chroma_mean_var",
    "ratio_mfcc_diff_centroid_var",
]


class TeeLogger:
    """Duplicate stdout to both console and a run_log.txt file."""

    def __init__(self, log_path: Path, append: bool = False):
        self.terminal = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "a" if append else "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def set_deterministic(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_info():
    commit = "NOT_FOUND"
    dirty = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = len(status) > 0
    except Exception:
        pass
    return {"git_commit": commit, "working_tree_dirty": dirty}


def collect_hardware_info():
    cpu_name = platform.processor()
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass

    driver_ver = "N/A"
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if smi:
            driver_ver = smi.splitlines()[0].strip()
    except Exception:
        pass

    cuda_avail = torch.cuda.is_available()
    hw = {
        "os": platform.platform(),
        "cpu_model": cpu_name,
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "cuda_available": cuda_avail,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_avail else "CPU",
        "cuda_version": torch.version.cuda if cuda_avail else "N/A",
        "nvidia_driver_version": driver_ver,
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_avail
        else 0.0,
    }
    return hw


def build_cleaned_dataset():
    """Fix 1: Build cleaned track list removing jazz.00054 and exact MD5 duplicates."""
    raw_files = []
    for genre_dir in sorted(AUDIO_DIR.iterdir()):
        if genre_dir.is_dir():
            for af in sorted(genre_dir.glob("*.wav")):
                raw_files.append((af.name, genre_dir.name, str(af)))

    by_hash = defaultdict(list)
    for fn, genre, path in raw_files:
        with open(path, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        by_hash[h].append((fn, genre, path))

    kept = []
    removed = [
        {
            "filename": "jazz.00054.wav",
            "genre": "jazz",
            "source": "csv_only_missing_from_audio_dir",
            "reason": "known_corrupted_gtzan_track_absent_from_audio_dir",
        }
    ]

    for h, items in sorted(by_hash.items(), key=lambda kv: kv[1][0][0]):
        genres_in_group = set(x[1] for x in items)
        if len(items) == 1:
            fn, g, p = items[0]
            if fn == "jazz.00054.wav":
                removed.append(
                    {"filename": fn, "genre": g, "md5": h, "reason": "known_corrupted_track"}
                )
            else:
                kept.append({"filename": fn, "genre": g, "path": p, "md5": h})
        elif len(genres_in_group) > 1:
            for fn, g, p in items:
                removed.append(
                    {
                        "filename": fn,
                        "genre": g,
                        "md5": h,
                        "reason": "cross_genre_md5_duplicate_both_removed",
                    }
                )
        else:
            kept.append(
                {
                    "filename": items[0][0],
                    "genre": items[0][1],
                    "path": items[0][2],
                    "md5": h,
                }
            )
            for fn, g, p in items[1:]:
                removed.append(
                    {
                        "filename": fn,
                        "genre": g,
                        "md5": h,
                        "reason": f"within_genre_md5_duplicate_of_{items[0][0]}",
                    }
                )

    kept_sorted = sorted(kept, key=lambda x: x["filename"])
    per_class_counts = defaultdict(int)
    for item in kept_sorted:
        per_class_counts[item["genre"]] += 1

    cleaning_report = {
        "total_audio_files_scanned": len(raw_files),
        "total_csv_30s_rows_before_cleaning": int(len(pd.read_csv(CSV_30S_PATH))),
        "cleaned_track_count": len(kept_sorted),
        "removed_count_on_disk": len(raw_files) - len(kept_sorted),
        "removed_count_from_csv": int(len(pd.read_csv(CSV_30S_PATH))) - len(kept_sorted),
        "per_class_counts": dict(sorted(per_class_counts.items())),
        "removed_tracks": removed,
        "cleaned_tracks": kept_sorted,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "dataset_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)
    return cleaning_report


def build_unified_split(cleaning_report):
    """Fix 2: Single stratified 70/15/15 track-level split (seed 42) with integrity assertions."""
    df_tracks = pd.DataFrame(cleaning_report["cleaned_tracks"])
    train_df, temp_df = train_test_split(
        df_tracks, test_size=0.30, random_state=SPLIT_SEED, stratify=df_tracks["genre"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SPLIT_SEED, stratify=temp_df["genre"]
    )

    tr_fns = set(train_df["filename"])
    va_fns = set(val_df["filename"])
    te_fns = set(test_df["filename"])
    assert len(tr_fns & va_fns) == 0
    assert len(tr_fns & te_fns) == 0
    assert len(va_fns & te_fns) == 0

    tr_md5 = set(train_df["md5"])
    va_md5 = set(val_df["md5"])
    te_md5 = set(test_df["md5"])
    assert len(tr_md5 & va_md5) == 0
    assert len(tr_md5 & te_md5) == 0
    assert len(va_md5 & te_md5) == 0

    df_3s = pd.read_csv(CSV_3S_PATH)
    df_3s["base_track"] = df_3s["filename"].apply(lambda x: ".".join(x.split(".")[:2]) + ".wav")
    seg_tr = df_3s[df_3s["base_track"].isin(tr_fns)]
    seg_va = df_3s[df_3s["base_track"].isin(va_fns)]
    seg_te = df_3s[df_3s["base_track"].isin(te_fns)]
    assert len(set(seg_tr["base_track"]) & set(seg_va["base_track"])) == 0
    assert len(set(seg_tr["base_track"]) & set(seg_te["base_track"])) == 0
    assert len(set(seg_va["base_track"]) & set(seg_te["base_track"])) == 0

    split_data = {
        "split_seed": SPLIT_SEED,
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "track_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total": len(df_tracks),
        },
        "segment_3s_counts": {
            "train": int(len(seg_tr)),
            "val": int(len(seg_va)),
            "test": int(len(seg_te)),
            "total": int(len(seg_tr) + len(seg_va) + len(seg_te)),
        },
        "per_class_counts": {
            "train": train_df["genre"].value_counts().sort_index().to_dict(),
            "val": val_df["genre"].value_counts().sort_index().to_dict(),
            "test": test_df["genre"].value_counts().sort_index().to_dict(),
        },
        "integrity_checks": {
            "track_overlap_train_val": 0,
            "track_overlap_train_test": 0,
            "track_overlap_val_test": 0,
            "md5_overlap_train_val": 0,
            "md5_overlap_train_test": 0,
            "md5_overlap_val_test": 0,
            "segment_3s_track_overlap": 0,
        },
        "train_tracks": sorted(train_df["filename"].tolist()),
        "val_tracks": sorted(val_df["filename"].tolist()),
        "test_tracks": sorted(test_df["filename"].tolist()),
    }

    with open(RESULTS_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)
    return split_data


def add_handcrafted_acoustic_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Fix 3: 7 hand-crafted acoustic ratio features."""
    out = df.copy()
    out["ratio_centroid_bandwidth"] = out["spectral_centroid_mean"] / (
        out["spectral_bandwidth_mean"] + 1e-5
    )
    out["ratio_rolloff_zcr"] = out["rolloff_mean"] * out["zero_crossing_rate_mean"]
    out["ratio_inv_tempo_rms_var"] = 1.0 / (out["tempo"] + out["rms_var"] * 1000.0 + 1e-5)
    out["ratio_rms_bandwidth_var"] = out["rms_mean"] * out["spectral_bandwidth_var"] / 1e5
    out["ratio_mfcc2_var_chroma"] = out["mfcc2_var"] / (out["chroma_stft_mean"] + 1e-5)
    out["ratio_chroma_mean_var"] = out["chroma_stft_mean"] / (out["chroma_stft_var"] + 1e-5)
    out["ratio_mfcc_diff_centroid_var"] = (out["mfcc1_mean"] - out["mfcc3_mean"]) / (
        out["spectral_centroid_var"] / 1e5 + 1e-5
    )
    return out


# ============================================================================
# Neural Architectures (matching notebook layer definitions cleanly)
# ============================================================================
class AcousticRatioMLP(nn.Module):
    def __init__(self, in_features=64, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class SpecAugment(nn.Module):
    def __init__(self, freq_mask_max=15, time_mask_max=15, n_freq_masks=1, n_time_masks=1):
        super().__init__()
        self.freq_mask_max = freq_mask_max
        self.time_mask_max = time_mask_max
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def forward(self, x):
        if not self.training:
            return x
        b, c, f, t = x.shape
        device = x.device
        for _ in range(self.n_freq_masks):
            f_mask_len = torch.randint(0, self.freq_mask_max + 1, (b,), device=device)
            f0 = (torch.rand(b, device=device) * (f - f_mask_len).clamp(min=1).float()).long()
            freq_idx = torch.arange(f, device=device).unsqueeze(0)
            mask = (freq_idx >= f0.unsqueeze(1)) & (freq_idx < (f0 + f_mask_len).unsqueeze(1))
            x = x.masked_fill(mask.view(b, 1, f, 1), 0.0)
        for _ in range(self.n_time_masks):
            t_mask_len = torch.randint(0, self.time_mask_max + 1, (b,), device=device)
            t0 = (torch.rand(b, device=device) * (t - t_mask_len).clamp(min=1).float()).long()
            time_idx = torch.arange(t, device=device).unsqueeze(0)
            mask = (time_idx >= t0.unsqueeze(1)) & (time_idx < (t0 + t_mask_len).unsqueeze(1))
            x = x.masked_fill(mask.view(b, 1, 1, t), 0.0)
        return x


class CNNModel(nn.Module):
    def __init__(self, num_classes=10, bn_momentum=0.1):
        super().__init__()
        self.spec_augment = SpecAugment()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32, momentum=bn_momentum)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64, momentum=bn_momentum)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128, momentum=bn_momentum)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.3)

        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128, momentum=bn_momentum)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout(0.3)

        self.fc1 = nn.Linear(128, 256)
        self.bn_fc1 = nn.BatchNorm1d(256, momentum=bn_momentum)
        self.dropout_fc1 = nn.Dropout(0.4)

        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128, momentum=bn_momentum)
        self.dropout_fc2 = nn.Dropout(0.4)

        self.fc_out = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.spec_augment(x)
        x = self.dropout1(self.pool1(self.relu(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu(self.bn3(self.conv3(x)))))
        x = self.dropout4(self.pool4(self.relu(self.bn4(self.conv4(x)))))
        x = torch.mean(x, dim=[2, 3])
        x = self.dropout_fc1(self.relu(self.bn_fc1(self.fc1(x))))
        x = self.dropout_fc2(self.relu(self.bn_fc2(self.fc2(x))))
        return self.fc_out(x)


class AttentionPooling(nn.Module):
    def __init__(self, in_features, units=64):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_features, units))
        self.b = nn.Parameter(torch.zeros(units))
        self.u = nn.Parameter(torch.empty(units, 1))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.u)

    def forward(self, x):
        score = torch.tanh(torch.matmul(x, self.W) + self.b)
        score = torch.matmul(score, self.u)
        weights = torch.softmax(score, dim=1)
        return torch.sum(x * weights, dim=1)


class CRNNModel(nn.Module):
    def __init__(self, num_classes=10, bn_momentum=0.1):
        super().__init__()
        self.spec_augment = SpecAugment()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32, momentum=bn_momentum)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64, momentum=bn_momentum)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128, momentum=bn_momentum)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.dropout3 = nn.Dropout(0.3)

        self.lstm1 = nn.LSTM(
            input_size=2048, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True
        )
        self.dropout_lstm1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(
            input_size=128, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True
        )
        self.dropout_lstm2 = nn.Dropout(0.4)
        self.attention = AttentionPooling(in_features=128, units=64)

        self.fc1 = nn.Linear(128, 128)
        self.bn_fc1 = nn.BatchNorm1d(128, momentum=bn_momentum)
        self.dropout_fc1 = nn.Dropout(0.4)
        self.fc_out = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.spec_augment(x)
        x = self.dropout1(self.pool1(self.relu(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu(self.bn3(self.conv3(x)))))
        x = x.permute(0, 3, 2, 1)
        b, t, f, c = x.shape
        x = x.reshape(b, t, f * c)
        x, _ = self.lstm1(x)
        x = self.dropout_lstm1(x)
        x, _ = self.lstm2(x)
        x = self.dropout_lstm2(x)
        x = self.attention(x)
        x = self.dropout_fc1(self.relu(self.bn_fc1(self.fc1(x))))
        return self.fc_out(x)


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def save_params_json():
    params = {
        "AcousticRatioMLP": count_parameters(AcousticRatioMLP(in_features=64, num_classes=10)),
        "CNNModel": count_parameters(CNNModel(num_classes=10)),
        "CRNNModel": count_parameters(CRNNModel(num_classes=10)),
    }
    with open(RESULTS_DIR / "params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    return params


def compute_metrics_dict(y_true, y_pred, class_names):
    rep = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    per_class = {}
    for cname in class_names:
        per_class[cname] = {
            "precision": float(rep[cname]["precision"]),
            "recall": float(rep[cname]["recall"]),
            "f1": float(rep[cname]["f1-score"]),
            "support": int(rep[cname]["support"]),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": per_class,
    }


def save_confusion_matrix_artifacts(y_true, y_pred, class_names, out_dir: Path, prefix: str):
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(out_dir / f"confusion_matrix_{prefix}.csv")

    plt.figure(figsize=(8.5, 7), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted Genre")
    plt.ylabel("True Genre")
    plt.title(f"Confusion Matrix - {prefix} (Acc: {accuracy_score(y_true, y_pred)*100:.2f}%)")
    plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{prefix}.png", dpi=300)
    plt.close()


def save_training_curves(history: dict, out_dir: Path, model_name: str):
    df_hist = pd.DataFrame(history)
    df_hist.insert(0, "epoch", range(1, len(df_hist) + 1))
    df_hist.to_csv(out_dir / f"training_log_{model_name}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    axes[0].plot(df_hist["epoch"], df_hist["train_loss"], label="Train Loss")
    axes[0].plot(df_hist["epoch"], df_hist["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(df_hist["epoch"], df_hist["train_acc"], label="Train Accuracy")
    axes[1].plot(df_hist["epoch"], df_hist["val_acc"], label="Val Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_dir / f"curves_{model_name}.png", dpi=300)
    plt.close()


def run_roar_tabular(X_train, y_train, X_test, y_test, feature_names, seed: int, out_dir: Path):
    """Fix 5: SHAP computed on TRAIN set; ROAR uses max_depth=4 everywhere; evaluated on TEST vs random baseline."""
    xgb_device = "cpu"
    base_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=seed,
        eval_metric="mlogloss",
        tree_method="hist",
        device=xgb_device,
        n_jobs=4,
    )
    base_model.fit(X_train, y_train)
    base_test_acc = float(accuracy_score(y_test, base_model.predict(X_test)))

    # Patch SHAP for XGBoost >=2.0/3.0 vector base_score
    sys.path.insert(0, str((REPO_ROOT / "src").resolve()))
    from faithfulness_eval import extract_mean_shap_importance, patch_shap_for_xgboost

    patch_shap_for_xgboost()
    explainer = shap.TreeExplainer(base_model)
    shap_train = explainer.shap_values(X_train)
    mean_shap = extract_mean_shap_importance(shap_train, X_train.shape[1])
    shap_ranked_idx = np.argsort(mean_shap)[::-1]

    steps = list(range(0, 101, 10))
    n_features = X_train.shape[1]
    majority_cls = int(np.bincount(y_train).argmax())
    majority_acc = float(accuracy_score(y_test, np.full_like(y_test, majority_cls)))

    def eval_order(order_idx, run_seed):
        del_accs, ins_accs = [], []
        for s in steps:
            k = int(round((s / 100.0) * n_features))
            # Deletion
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
                    device=xgb_device,
                    n_jobs=4,
                )
                clf.fit(X_train[:, keep_del], y_train)
                del_accs.append(float(accuracy_score(y_test, clf.predict(X_test[:, keep_del]))))
            # Insertion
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
                    device=xgb_device,
                    n_jobs=4,
                )
                clf.fit(X_train[:, keep_ins], y_train)
                ins_accs.append(float(accuracy_score(y_test, clf.predict(X_test[:, keep_ins]))))
        return del_accs, ins_accs

    shap_del, shap_ins = eval_order(shap_ranked_idx, seed)

    # Random feature-ranking baseline (1 seeded permutation per seed; 3 across seeds)
    rng = np.random.RandomState(seed)
    rand_del_runs, rand_ins_runs = [], []
    for perm_i in range(1):
        rand_order = rng.permutation(n_features)
        r_del, r_ins = eval_order(rand_order, seed + 100 + perm_i)
        rand_del_runs.append(r_del)
        rand_ins_runs.append(r_ins)

    rand_del_mean = np.mean(rand_del_runs, axis=0).tolist()
    rand_del_std = np.std(rand_del_runs, axis=0).tolist()
    rand_ins_mean = np.mean(rand_ins_runs, axis=0).tolist()
    rand_ins_std = np.std(rand_ins_runs, axis=0).tolist()

    roar_out = {
        "scope": "Tabular XGBoost (57 base features, max_depth=4); SHAP ranked on TRAIN set; ROAR retrained with max_depth=4 and evaluated on TEST set",
        "base_model_test_accuracy": base_test_acc,
        "steps_pct": steps,
        "shap_deletion_accs": shap_del,
        "shap_insertion_accs": shap_ins,
        "random_baseline_permutations": 1,
        "random_deletion_mean": rand_del_mean,
        "random_deletion_std": rand_del_std,
        "random_insertion_mean": rand_ins_mean,
        "random_insertion_std": rand_ins_std,
        "top_10_train_shap_features": [
            {"feature": feature_names[i], "mean_abs_shap": float(mean_shap[i])}
            for i in shap_ranked_idx[:10]
        ],
    }
    with open(out_dir / "roar_results.json", "w", encoding="utf-8") as f:
        json.dump(roar_out, f, indent=2)

    # Plot SHAP ROAR vs Random Baseline
    plt.figure(figsize=(9, 5), dpi=300)
    plt.plot(steps, [v * 100 for v in shap_del], "r-o", lw=2.2, label="SHAP Deletion (Train-Ranked)")
    plt.plot(steps, [v * 100 for v in shap_ins], "g-s", lw=2.2, label="SHAP Insertion (Train-Ranked)")
    plt.plot(steps, [v * 100 for v in rand_del_mean], "r--^", alpha=0.65, label="Random Deletion Baseline (mean)")
    plt.plot(steps, [v * 100 for v in rand_ins_mean], "g--v", alpha=0.65, label="Random Insertion Baseline (mean)")
    plt.xlabel("Percentage of Features Modified (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title(f"ROAR Evaluation on Tabular XGBoost (Seed {seed})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "roar_curves.png", dpi=300)
    plt.close()

    return roar_out


def run_tabular_stage(split_data):
    """Run LR, RF, XGBoost 30s, XGBoost 3s, AcousticRatioMLP, and ROAR for seeds 42, 43, 44."""
    df30_raw = pd.read_csv(CSV_30S_PATH)
    df30 = add_handcrafted_acoustic_ratios(df30_raw)
    base_57_cols = [c for c in df30_raw.columns if c not in ["filename", "length", "label"]]
    mlp_64_cols = base_57_cols + HAND_CRAFTED_RATIO_NAMES

    le = LabelEncoder()
    le.fit(sorted(split_data["per_class_counts"]["train"].keys()))
    class_names = list(le.classes_)

    df30_idx = df30.set_index("filename")
    tr_fns = split_data["train_tracks"]
    va_fns = split_data["val_tracks"]
    te_fns = split_data["test_tracks"]

    X_tr_57 = df30_idx.loc[tr_fns, base_57_cols].values
    X_va_57 = df30_idx.loc[va_fns, base_57_cols].values
    X_te_57 = df30_idx.loc[te_fns, base_57_cols].values

    X_tr_64 = df30_idx.loc[tr_fns, mlp_64_cols].values
    X_va_64 = df30_idx.loc[va_fns, mlp_64_cols].values
    X_te_64 = df30_idx.loc[te_fns, mlp_64_cols].values

    y_tr = le.transform(df30_idx.loc[tr_fns, "label"].values)
    y_va = le.transform(df30_idx.loc[va_fns, "label"].values)
    y_te = le.transform(df30_idx.loc[te_fns, "label"].values)

    # 3-second CSV aligned strictly to unified split
    df3s = pd.read_csv(CSV_3S_PATH)
    df3s["base_track"] = df3s["filename"].apply(lambda x: ".".join(x.split(".")[:2]) + ".wav")
    feat_3s_cols = [c for c in df3s.columns if c not in ["filename", "length", "label", "base_track"]]
    df3s_tr = df3s[df3s["base_track"].isin(set(tr_fns))].copy()
    df3s_va = df3s[df3s["base_track"].isin(set(va_fns))].copy()
    df3s_te = df3s[df3s["base_track"].isin(set(te_fns))].copy()

    X_tr_3s = df3s_tr[feat_3s_cols].values
    y_tr_3s = le.transform(df3s_tr["label"].values)
    X_va_3s = df3s_va[feat_3s_cols].values
    y_va_3s = le.transform(df3s_va["label"].values)
    X_te_3s = df3s_te[feat_3s_cols].values

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xgb_device = "cpu"

    for seed in SEEDS:
        t0 = time.time()
        seed_dir = RESULTS_DIR / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        set_deterministic(seed)

        print(f"\n==================== TABULAR STAGE: SEED {seed} ====================")
        report_lines = [f"=== Classification Reports (Seed {seed}) ===\n"]
        seed_metrics = {"seed": seed, "models": {}, "predictions": {}}

        # Scaler for 57-dim tabular baselines (MinMax fit on train only)
        mm_57 = MinMaxScaler()
        X_tr_57_mm = mm_57.fit_transform(X_tr_57)
        X_te_57_mm = mm_57.transform(X_te_57)

        # 1. Majority Class Baseline
        maj = DummyClassifier(strategy="most_frequent")
        maj.fit(X_tr_57_mm, y_tr)
        maj_pred = maj.predict(X_te_57_mm)
        seed_metrics["models"]["Majority_Baseline"] = compute_metrics_dict(y_te, maj_pred, class_names)
        seed_metrics["predictions"]["Majority_Baseline"] = maj_pred.tolist()

        # 2. Logistic Regression (57 features)
        lr = LogisticRegression(max_iter=1000, random_state=seed)
        lr.fit(X_tr_57_mm, y_tr)
        lr_pred = lr.predict(X_te_57_mm)
        seed_metrics["models"]["Logistic_Regression"] = compute_metrics_dict(y_te, lr_pred, class_names)
        seed_metrics["predictions"]["Logistic_Regression"] = lr_pred.tolist()
        save_confusion_matrix_artifacts(y_te, lr_pred, class_names, seed_dir, "Logistic_Regression")
        report_lines.append(
            f"\n--- Logistic Regression ---\n{classification_report(y_te, lr_pred, target_names=class_names, zero_division=0)}"
        )

        # 3. Random Forest (57 features)
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        rf.fit(X_tr_57_mm, y_tr)
        rf_pred = rf.predict(X_te_57_mm)
        seed_metrics["models"]["Random_Forest"] = compute_metrics_dict(y_te, rf_pred, class_names)
        seed_metrics["predictions"]["Random_Forest"] = rf_pred.tolist()
        save_confusion_matrix_artifacts(y_te, rf_pred, class_names, seed_dir, "Random_Forest")
        report_lines.append(
            f"\n--- Random Forest ---\n{classification_report(y_te, rf_pred, target_names=class_names, zero_division=0)}"
        )

        # 4. XGBoost 30s (57 features, StandardScaler, max_depth=4 - same as ROAR)
        ss_57 = StandardScaler()
        X_tr_57_ss = ss_57.fit_transform(X_tr_57)
        X_te_57_ss = ss_57.transform(X_te_57)
        xgb30 = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            random_state=seed,
            eval_metric="mlogloss",
            tree_method="hist",
            device=xgb_device,
        )
        xgb30.fit(X_tr_57_ss, y_tr)
        xgb30_pred = xgb30.predict(X_te_57_ss)
        seed_metrics["models"]["XGBoost_30s"] = compute_metrics_dict(y_te, xgb30_pred, class_names)
        seed_metrics["predictions"]["XGBoost_30s"] = xgb30_pred.tolist()
        save_confusion_matrix_artifacts(y_te, xgb30_pred, class_names, seed_dir, "XGBoost_30s")
        report_lines.append(
            f"\n--- XGBoost 30s ---\n{classification_report(y_te, xgb30_pred, target_names=class_names, zero_division=0)}"
        )

        # 5. ROAR on XGBoost 30s (SHAP on train, max_depth=4, eval on test vs random)
        print(f"  [Seed {seed}] Running ROAR on XGBoost_30s...", flush=True)
        roar_out = run_roar_tabular(
            X_tr_57_ss, y_tr, X_te_57_ss, y_te, base_57_cols, seed, seed_dir
        )
        seed_metrics["roar"] = roar_out

        # 6. XGBoost 3s Segment-Level -> Track Aggregation
        print(f"  [Seed {seed}] Running XGBoost_3s RandomizedSearchCV...", flush=True)
        mm_3s = MinMaxScaler()
        X_tr_3s_mm = mm_3s.fit_transform(X_tr_3s)
        X_va_3s_mm = mm_3s.transform(X_va_3s)
        X_te_3s_mm = mm_3s.transform(X_te_3s)

        base_xgb = xgb.XGBClassifier(
            random_state=seed,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_jobs=1,
        )
        param_dist = {
            "n_estimators": [100, 200, 300],
            "max_depth": [4, 5, 6],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.7, 1.0],
        }
        search = RandomizedSearchCV(
            base_xgb,
            param_distributions=param_dist,
            n_iter=10,
            cv=3,
            scoring="f1_macro",
            random_state=seed,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_tr_3s_mm, y_tr_3s)
        print(f"  [Seed {seed}] XGBoost_3s best params: {search.best_params_}", flush=True)
        xgb3s = xgb.XGBClassifier(
            early_stopping_rounds=20,
            **search.best_params_,
            random_state=seed,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            n_jobs=1,
        )
        xgb3s.fit(X_tr_3s_mm, y_tr_3s, eval_set=[(X_va_3s_mm, y_va_3s)], verbose=False)

        va_seg_probs = xgb3s.predict_proba(X_va_3s_mm)
        te_seg_probs = xgb3s.predict_proba(X_te_3s_mm)
        df3s_va["prob"] = list(va_seg_probs)
        df3s_te["prob"] = list(te_seg_probs)

        va_track_probs = df3s_va.groupby("base_track")["prob"].apply(lambda x: np.mean(x.tolist(), axis=0))
        te_track_probs = df3s_te.groupby("base_track")["prob"].apply(lambda x: np.mean(x.tolist(), axis=0))
        va_probs_xgb3s = np.stack([va_track_probs[fn] for fn in va_fns])
        te_probs_xgb3s = np.stack([te_track_probs[fn] for fn in te_fns])
        xgb3s_pred = np.argmax(te_probs_xgb3s, axis=1)

        seed_metrics["models"]["XGBoost_3s"] = compute_metrics_dict(y_te, xgb3s_pred, class_names)
        seed_metrics["models"]["XGBoost_3s"]["best_params"] = search.best_params_
        seed_metrics["predictions"]["XGBoost_3s"] = xgb3s_pred.tolist()
        np.savez(seed_dir / "xgb3s_probs.npz", val_probs=va_probs_xgb3s, test_probs=te_probs_xgb3s)
        save_confusion_matrix_artifacts(y_te, xgb3s_pred, class_names, seed_dir, "XGBoost_3s")
        report_lines.append(
            f"\n--- XGBoost 3s (Track-Aggregated) ---\n{classification_report(y_te, xgb3s_pred, target_names=class_names, zero_division=0)}"
        )

        # 7. AcousticRatioMLP (64 features = 57 base + 7 hand-crafted acoustic ratio features)
        ss_64 = StandardScaler()
        X_tr_64_ss = ss_64.fit_transform(X_tr_64)
        X_va_64_ss = ss_64.transform(X_va_64)
        X_te_64_ss = ss_64.transform(X_te_64)

        g = torch.Generator()
        g.manual_seed(seed)
        tr_loader_mlp = DataLoader(
            TensorDataset(torch.tensor(X_tr_64_ss, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
            batch_size=32,
            shuffle=True,
            generator=g,
            worker_init_fn=seed_worker,
        )
        va_loader_mlp = DataLoader(
            TensorDataset(torch.tensor(X_va_64_ss, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long)),
            batch_size=32,
            shuffle=False,
        )
        te_loader_mlp = DataLoader(
            TensorDataset(torch.tensor(X_te_64_ss, dtype=torch.float32), torch.tensor(y_te, dtype=torch.long)),
            batch_size=32,
            shuffle=False,
        )

        mlp = AcousticRatioMLP(in_features=64, num_classes=10).to(device)
        crit_mlp = nn.CrossEntropyLoss()
        opt_mlp = optim.Adam(mlp.parameters(), lr=0.001, weight_decay=1e-3)
        sched_mlp = optim.lr_scheduler.ReduceLROnPlateau(opt_mlp, mode="min", factor=0.5, patience=5)

        best_val_loss = float("inf")
        best_wts = None
        pat_cnt = 0
        mlp_hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}

        for ep in range(1, 51):
            mlp.train()
            r_loss, r_corr, r_tot = 0.0, 0, 0
            for xb, yb in tr_loader_mlp:
                xb, yb = xb.to(device), yb.to(device)
                opt_mlp.zero_grad()
                out = mlp(xb)
                loss = crit_mlp(out, yb)
                loss.backward()
                opt_mlp.step()
                r_loss += loss.item() * xb.size(0)
                r_corr += (out.argmax(1) == yb).sum().item()
                r_tot += xb.size(0)

            mlp.eval()
            v_loss, v_corr, v_tot = 0.0, 0, 0
            with torch.no_grad():
                for xb, yb in va_loader_mlp:
                    xb, yb = xb.to(device), yb.to(device)
                    out = mlp(xb)
                    v_loss += crit_mlp(out, yb).item() * xb.size(0)
                    v_corr += (out.argmax(1) == yb).sum().item()
                    v_tot += xb.size(0)
            tr_l, tr_a = r_loss / r_tot, r_corr / r_tot
            va_l, va_a = v_loss / v_tot, v_corr / v_tot
            mlp_hist["train_loss"].append(tr_l)
            mlp_hist["train_acc"].append(tr_a)
            mlp_hist["val_loss"].append(va_l)
            mlp_hist["val_acc"].append(va_a)
            mlp_hist["lr"].append(opt_mlp.param_groups[0]["lr"])

            sched_mlp.step(va_l)
            if va_l < best_val_loss:
                best_val_loss = va_l
                best_wts = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
                pat_cnt = 0
            else:
                pat_cnt += 1
                if pat_cnt >= 15:
                    break

        mlp.load_state_dict({k: v.to(device) for k, v in best_wts.items()})
        mlp.eval()
        mlp_preds = []
        with torch.no_grad():
            for xb, _ in te_loader_mlp:
                mlp_preds.append(mlp(xb.to(device)).argmax(1).cpu().numpy())
        mlp_pred = np.concatenate(mlp_preds)
        seed_metrics["models"]["AcousticRatio_MLP"] = compute_metrics_dict(y_te, mlp_pred, class_names)
        seed_metrics["models"]["AcousticRatio_MLP"]["epochs_run"] = len(mlp_hist["train_loss"])
        seed_metrics["predictions"]["AcousticRatio_MLP"] = mlp_pred.tolist()
        save_training_curves(mlp_hist, seed_dir, "AcousticRatio_MLP")
        save_confusion_matrix_artifacts(y_te, mlp_pred, class_names, seed_dir, "AcousticRatio_MLP")
        report_lines.append(
            f"\n--- AcousticRatio MLP ---\n{classification_report(y_te, mlp_pred, target_names=class_names, zero_division=0)}"
        )

        with open(seed_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(seed_metrics, f, indent=2)
        with open(seed_dir / "classification_report.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))

        print(
            f"Seed {seed} Tabular Complete ({time.time()-t0:.1f}s): "
            + " | ".join(
                f"{m}={seed_metrics['models'][m]['accuracy']*100:.2f}%"
                for m in ["Majority_Baseline", "Logistic_Regression", "Random_Forest", "XGBoost_30s", "XGBoost_3s", "AcousticRatio_MLP"]
            )
        )


def extract_clean_log_mel_spectrograms(cleaning_report):
    """Extract fresh 128-mel x 130-frame log-mel spectrograms (no reuse of old .npy caches)."""
    tracks = cleaning_report["cleaned_tracks"]
    specs_list = []
    print(f"\nExtracting fresh log-mel spectrograms for {len(tracks)} cleaned tracks...")
    t0 = time.time()
    for idx, item in enumerate(tracks):
        if (idx + 1) % 200 == 0 or (idx + 1) == len(tracks):
            print(f"  Spectrogram progress: {idx+1}/{len(tracks)} ({time.time()-t0:.1f}s)")
        y, sr = librosa.load(item["path"], sr=22050)
        seg_len = 3 * sr
        track_specs = []
        for i in range(10):
            start = i * seg_len
            end = start + seg_len
            if end <= len(y):
                y_seg = y[start:end]
            else:
                y_seg = np.pad(y[start:], (0, max(0, seg_len - len(y[start:]))), "constant")
            mel = librosa.feature.melspectrogram(y=y_seg, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
            track_specs.append(librosa.power_to_db(mel, ref=np.max).astype(np.float32))
        specs_list.append(np.stack(track_specs, axis=0))
    return np.stack(specs_list, axis=0)  # (984, 10, 128, 130)


def extract_train_augmentations(train_items, seed: int, return_by_track: bool = False):
    """Create pitch-shift and time-stretch augmented training segments (train tracks only)."""
    np.random.seed(seed)
    aug_specs_by_track, aug_lbl_by_track = [], []
    t0 = time.time()
    print(f"  Generating fresh training audio augmentations (seed={seed}, tracks={len(train_items)})...")
    for idx, (item, label_id) in enumerate(train_items):
        if (idx + 1) % 200 == 0 or (idx + 1) == len(train_items):
            print(f"    Augmenting track {idx+1}/{len(train_items)} ({time.time()-t0:.1f}s)")
        y, sr = librosa.load(item["path"], sr=22050)
        seg_len = 3 * sr
        n_steps = np.random.uniform(-2, 2)
        rate = np.random.uniform(0.9, 1.1)
        y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
        y_stretch = librosa.effects.time_stretch(y, rate=rate)
        track_specs = []
        for y_var in (y_pitch, y_stretch):
            n_seg = len(y_var) // seg_len
            for i in range(min(10, max(n_seg, 1))):
                start = i * seg_len
                end = start + seg_len
                if end <= len(y_var):
                    y_seg = y_var[start:end]
                else:
                    y_seg = np.pad(y_var[start:], (0, max(0, seg_len - len(y_var[start:]))), "constant")
                mel = librosa.feature.melspectrogram(y=y_seg, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
                track_specs.append(librosa.power_to_db(mel, ref=np.max).astype(np.float32))
        aug_specs_by_track.append(np.stack(track_specs, axis=0))
        aug_lbl_by_track.append(np.full(len(track_specs), label_id, dtype=np.int64))
    if return_by_track:
        return aug_specs_by_track, aug_lbl_by_track
    return np.concatenate(aug_specs_by_track, axis=0), np.concatenate(aug_lbl_by_track, axis=0)


def train_deep_model(model, tr_loader, va_loader, device, seed: int, model_name: str, out_dir: Path, save_curves: bool = True):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val_acc = -1.0
    best_wts = None
    no_improve = 0
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}

    for ep in range(1, 51):
        ep_t0 = time.time()
        model.train()
        r_loss, r_corr, r_tot = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            r_loss += loss.item() * xb.size(0)
            r_corr += (out.argmax(1) == yb).sum().item()
            r_tot += xb.size(0)

        model.eval()
        v_loss, v_corr, v_tot = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                v_loss += criterion(out, yb).item() * xb.size(0)
                v_corr += (out.argmax(1) == yb).sum().item()
                v_tot += xb.size(0)

        tr_l, tr_a = r_loss / r_tot, r_corr / r_tot
        va_l, va_a = v_loss / v_tot, v_corr / v_tot
        cur_lr = optimizer.param_groups[0]["lr"]
        hist["train_loss"].append(tr_l)
        hist["train_acc"].append(tr_a)
        hist["val_loss"].append(va_l)
        hist["val_acc"].append(va_a)
        hist["lr"].append(cur_lr)

        print(
            f"  [{model_name} seed={seed}] Ep {ep:02d}/50 ({time.time()-ep_t0:.1f}s) | "
            f"loss={tr_l:.4f} acc={tr_a:.4f} val_loss={va_l:.4f} val_acc={va_a:.4f} lr={cur_lr:.6f}"
        )
        if (time.time() - ep_t0) > 300.0:
            print(f"  [WARNING] [{model_name} seed={seed}] Epoch {ep} exceeded 5 min ({time.time()-ep_t0:.1f}s)!")
        scheduler.step(va_a)
        if va_a > best_val_acc:
            best_val_acc = va_a
            best_wts = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 15:
                print(f"  Early stopping triggered for {model_name} at epoch {ep}.")
                break

    model.load_state_dict({k: v.to(device) for k, v in best_wts.items()})
    if save_curves:
        save_training_curves(hist, out_dir, model_name)
    return model, hist


def predict_track_probs(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            p = torch.softmax(model(xb.to(device)), dim=1)
            probs.append(p.cpu().numpy())
    seg_probs = np.concatenate(probs, axis=0)
    return seg_probs.reshape(-1, 10, seg_probs.shape[1]).mean(axis=1)


def run_deep_and_stacking_stage(cleaning_report, split_data, seeds_to_run=None):
    """Run CNN, CRNN, Base Stacking, Augmented Stacking for specified seeds."""
    if seeds_to_run is None:
        seeds_to_run = SEEDS
    tracks = cleaning_report["cleaned_tracks"]
    fn_to_idx = {item["filename"]: i for i, item in enumerate(tracks)}
    le = LabelEncoder()
    le.fit(sorted(split_data["per_class_counts"]["train"].keys()))
    class_names = list(le.classes_)

    tr_fns = split_data["train_tracks"]
    va_fns = split_data["val_tracks"]
    te_fns = split_data["test_tracks"]

    tr_idx = [fn_to_idx[fn] for fn in tr_fns]
    va_idx = [fn_to_idx[fn] for fn in va_fns]
    te_idx = [fn_to_idx[fn] for fn in te_fns]

    y_all = le.transform([item["genre"] for item in tracks])
    y_tr_track = y_all[tr_idx]
    y_va_track = y_all[va_idx]
    y_te_track = y_all[te_idx]

    # Hand-crafted acoustic ratio features aligned to va_fns / te_fns
    df30 = add_handcrafted_acoustic_ratios(pd.read_csv(CSV_30S_PATH)).set_index("filename")
    p_va = df30.loc[va_fns, HAND_CRAFTED_RATIO_NAMES].values
    p_te = df30.loc[te_fns, HAND_CRAFTED_RATIO_NAMES].values

    X_specs = extract_clean_log_mel_spectrograms(cleaning_report)
    tr_mean = np.mean(X_specs[tr_idx], axis=(0, 1, 3), keepdims=True)
    tr_std = np.std(X_specs[tr_idx], axis=(0, 1, 3), keepdims=True) + 1e-6
    X_specs_norm = (X_specs - tr_mean) / tr_std

    X_tr_orig = X_specs_norm[tr_idx].reshape(-1, 1, 128, 130)
    y_tr_orig = np.repeat(y_tr_track, 10)
    X_va_t = torch.tensor(X_specs_norm[va_idx].reshape(-1, 1, 128, 130), dtype=torch.float32)
    y_va_t = torch.tensor(np.repeat(y_va_track, 10), dtype=torch.long)
    X_te_t = torch.tensor(X_specs_norm[te_idx].reshape(-1, 1, 128, 130), dtype=torch.float32)
    y_te_t = torch.tensor(np.repeat(y_te_track, 10), dtype=torch.long)

    va_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=128, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_mean_flat = tr_mean.reshape(1, 128, 1)
    mel_std_flat = tr_std.reshape(1, 128, 1)

    for seed in seeds_to_run:
        seed_t0 = time.time()
        seed_dir = RESULTS_DIR / f"seed_{seed}"
        set_deterministic(seed)
        print(f"\n==================== DEEP & STACKING STAGE: SEED {seed} ====================")

        train_items = [(tracks[i], int(y_all[i])) for i in tr_idx]
        assert len(train_items) == 688, f"Expected 688 training tracks, got {len(train_items)}"
        print(f"  Verified augmentation source: {len(train_items)} training tracks only (0 val/test tracks).")
        aug_raw, aug_lbl = extract_train_augmentations(train_items, seed)
        aug_norm = ((aug_raw - mel_mean_flat) / mel_std_flat)[:, np.newaxis, :, :]
        X_tr_full = np.concatenate([X_tr_orig, aug_norm], axis=0)
        y_tr_full = np.concatenate([y_tr_orig, aug_lbl], axis=0)
        print(f"  Seed {seed} training segments: {len(X_tr_orig)} orig + {len(aug_norm)} aug = {len(X_tr_full)}")

        g = torch.Generator()
        g.manual_seed(seed)
        tr_loader = DataLoader(
            TensorDataset(torch.tensor(X_tr_full, dtype=torch.float32), torch.tensor(y_tr_full, dtype=torch.long)),
            batch_size=128,
            shuffle=True,
            generator=g,
            worker_init_fn=seed_worker,
        )

        # CNN
        cnn = CNNModel(num_classes=10)
        cnn, cnn_hist = train_deep_model(cnn, tr_loader, va_loader, device, seed, "CNN", seed_dir)
        va_probs_cnn = predict_track_probs(cnn, va_loader, device)
        te_probs_cnn = predict_track_probs(cnn, te_loader, device)
        cnn_pred = np.argmax(te_probs_cnn, axis=1)
        np.savez(seed_dir / "cnn_probs.npz", val_probs=va_probs_cnn, test_probs=te_probs_cnn)
        torch.save(cnn.state_dict(), seed_dir / "cnn_best.pth")

        # CRNN (re-seed DataLoader generator identically)
        set_deterministic(seed)
        g_crnn = torch.Generator()
        g_crnn.manual_seed(seed)
        tr_loader_crnn = DataLoader(
            TensorDataset(torch.tensor(X_tr_full, dtype=torch.float32), torch.tensor(y_tr_full, dtype=torch.long)),
            batch_size=128,
            shuffle=True,
            generator=g_crnn,
            worker_init_fn=seed_worker,
        )
        crnn = CRNNModel(num_classes=10)
        crnn, crnn_hist = train_deep_model(crnn, tr_loader_crnn, va_loader, device, seed, "CRNN", seed_dir)
        va_probs_crnn = predict_track_probs(crnn, va_loader, device)
        te_probs_crnn = predict_track_probs(crnn, te_loader, device)
        crnn_pred = np.argmax(te_probs_crnn, axis=1)
        np.savez(seed_dir / "crnn_probs.npz", val_probs=va_probs_crnn, test_probs=te_probs_crnn)
        torch.save(crnn.state_dict(), seed_dir / "crnn_best.pth")

        # Load XGBoost 3s probabilities from tabular stage
        xgb_npz = np.load(seed_dir / "xgb3s_probs.npz")
        va_probs_xgb = xgb_npz["val_probs"]
        te_probs_xgb = xgb_npz["test_probs"]

        probavg_pred = np.argmax((te_probs_xgb + te_probs_cnn + te_probs_crnn) / 3.0, axis=1)

        # Fix 4: Meta-learner fit on validation set (NOT OOF)
        base_va = np.concatenate([va_probs_xgb, va_probs_cnn, va_probs_crnn], axis=1)
        base_te = np.concatenate([te_probs_xgb, te_probs_cnn, te_probs_crnn], axis=1)
        base_meta = LogisticRegression(C=1.0, random_state=seed, max_iter=1000)
        base_meta.fit(base_va, y_va_track)
        base_pred = base_meta.predict(base_te)

        aug_va = np.concatenate([base_va, p_va], axis=1)
        aug_te = np.concatenate([base_te, p_te], axis=1)
        sc_meta = StandardScaler()
        aug_va_s = sc_meta.fit_transform(aug_va)
        aug_te_s = sc_meta.transform(aug_te)
        aug_meta = LogisticRegression(C=0.5, random_state=seed, max_iter=1000)
        aug_meta.fit(aug_va_s, y_va_track)
        aug_pred = aug_meta.predict(aug_te_s)

        # Update metrics.json and classification_report.txt
        with open(seed_dir / "metrics.json", "r", encoding="utf-8") as f:
            seed_metrics = json.load(f)

        for mname, preds, ep_cnt in [
            ("CNN", cnn_pred, len(cnn_hist["train_loss"])),
            ("CRNN", crnn_pred, len(crnn_hist["train_loss"])),
            ("Prob_Averaging", probavg_pred, None),
            ("Base_Stacking", base_pred, None),
            ("Augmented_Stacking", aug_pred, None),
        ]:
            seed_metrics["models"][mname] = compute_metrics_dict(y_te_track, preds, class_names)
            if ep_cnt is not None:
                seed_metrics["models"][mname]["epochs_run"] = ep_cnt
            seed_metrics["predictions"][mname] = preds.tolist()
            save_confusion_matrix_artifacts(y_te_track, preds, class_names, seed_dir, mname)

        # Save primary confusion_matrix.csv / .png for Augmented_Stacking
        save_confusion_matrix_artifacts(y_te_track, aug_pred, class_names, seed_dir, "primary_augmented_stacking")

        seed_elapsed = time.time() - seed_t0
        seed_metrics["deep_stage_elapsed_sec"] = round(seed_elapsed, 2)
        with open(seed_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(seed_metrics, f, indent=2)

        with open(seed_dir / "classification_report.txt", "a", encoding="utf-8") as f:
            for mname, preds in [
                ("CNN", cnn_pred),
                ("CRNN", crnn_pred),
                ("Base_Stacking (meta-learner fit on validation set)", base_pred),
                ("Augmented_Stacking (meta-learner fit on validation set)", aug_pred),
            ]:
                f.write(
                    f"\n--- {mname} ---\n{classification_report(y_te_track, preds, target_names=class_names, zero_division=0)}"
                )

        print(
            f"Seed {seed} Deep & Stacking Complete ({seed_elapsed:.1f}s): "
            f"CNN={seed_metrics['models']['CNN']['accuracy']*100:.2f}% | "
            f"CRNN={seed_metrics['models']['CRNN']['accuracy']*100:.2f}% | "
            f"Prob_Avg={seed_metrics['models']['Prob_Averaging']['accuracy']*100:.2f}% | "
            f"Base_Stack={seed_metrics['models']['Base_Stacking']['accuracy']*100:.2f}% | "
            f"Aug_Stack={seed_metrics['models']['Augmented_Stacking']['accuracy']*100:.2f}%"
        )


def run_oof_and_prob_avg_stage(cleaning_report, split_data, seeds_to_run=None):
    """Run full CNN/CRNN (saving probs + checkpoints + Prob_Averaging) and 3-fold OOF stacking on 688 train tracks."""
    import gc

    if seeds_to_run is None:
        seeds_to_run = SEEDS
    tracks = cleaning_report["cleaned_tracks"]
    fn_to_idx = {item["filename"]: i for i, item in enumerate(tracks)}
    le = LabelEncoder()
    le.fit(sorted(split_data["per_class_counts"]["train"].keys()))
    class_names = list(le.classes_)

    tr_fns = split_data["train_tracks"]
    va_fns = split_data["val_tracks"]
    te_fns = split_data["test_tracks"]

    tr_idx = [fn_to_idx[fn] for fn in tr_fns]
    va_idx = [fn_to_idx[fn] for fn in va_fns]
    te_idx = [fn_to_idx[fn] for fn in te_fns]

    y_all = le.transform([item["genre"] for item in tracks])
    y_tr_track = y_all[tr_idx]
    y_va_track = y_all[va_idx]
    y_te_track = y_all[te_idx]

    df30 = add_handcrafted_acoustic_ratios(pd.read_csv(CSV_30S_PATH)).set_index("filename")
    p_tr = df30.loc[tr_fns, HAND_CRAFTED_RATIO_NAMES].values
    p_va = df30.loc[va_fns, HAND_CRAFTED_RATIO_NAMES].values
    p_te = df30.loc[te_fns, HAND_CRAFTED_RATIO_NAMES].values

    df3s = pd.read_csv(CSV_3S_PATH)
    df3s["base_track"] = df3s["filename"].apply(lambda x: ".".join(x.split(".")[:2]) + ".wav")
    feat_3s_cols = [c for c in df3s.columns if c not in ["filename", "length", "label", "base_track"]]

    X_specs = extract_clean_log_mel_spectrograms(cleaning_report)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Full-train normalized specs (688 train mean/std only)
    tr_mean = np.mean(X_specs[tr_idx], axis=(0, 1, 3), keepdims=True)
    tr_std = np.std(X_specs[tr_idx], axis=(0, 1, 3), keepdims=True) + 1e-6
    X_specs_norm = (X_specs - tr_mean) / tr_std
    mel_mean_flat = tr_mean.reshape(1, 128, 1)
    mel_std_flat = tr_std.reshape(1, 128, 1)

    X_tr_orig = X_specs_norm[tr_idx].reshape(-1, 1, 128, 130)
    y_tr_orig = np.repeat(y_tr_track, 10)
    X_va_t = torch.tensor(X_specs_norm[va_idx].reshape(-1, 1, 128, 130), dtype=torch.float32)
    y_va_t = torch.tensor(np.repeat(y_va_track, 10), dtype=torch.long)
    X_te_t = torch.tensor(X_specs_norm[te_idx].reshape(-1, 1, 128, 130), dtype=torch.float32)
    y_te_t = torch.tensor(np.repeat(y_te_track, 10), dtype=torch.long)

    va_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=128, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=128, shuffle=False)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
    folds = list(skf.split(np.arange(len(tr_fns)), y_tr_track))

    for seed in seeds_to_run:
        seed_t0 = time.time()
        seed_dir = RESULTS_DIR / f"seed_{seed}"
        with open(seed_dir / "metrics.json", "r", encoding="utf-8") as f:
            seed_metrics = json.load(f)
        xgb3s_best_params = seed_metrics["models"]["XGBoost_3s"]["best_params"]
        xgb_npz = np.load(seed_dir / "xgb3s_probs.npz")
        va_probs_xgb = xgb_npz["val_probs"]
        te_probs_xgb = xgb_npz["test_probs"]

        set_deterministic(seed)
        print(f"\n==================== OOF + PROB_AVG STAGE: SEED {seed} ====================")
        train_items = [(tracks[i], int(y_all[i])) for i in tr_idx]
        assert len(train_items) == 688, f"Expected 688 training tracks, got {len(train_items)}"
        aug_specs_by_track, aug_lbl_by_track = extract_train_augmentations(train_items, seed, return_by_track=True)
        aug_raw = np.concatenate(aug_specs_by_track, axis=0)
        aug_lbl = np.concatenate(aug_lbl_by_track, axis=0)

        # --- Part 1: Full-train CNN & CRNN (save probs + checkpoints + Prob_Averaging + ValFit) ---
        aug_norm_full = ((aug_raw - mel_mean_flat) / mel_std_flat)[:, np.newaxis, :, :]
        X_tr_full = np.concatenate([X_tr_orig, aug_norm_full], axis=0)
        y_tr_full = np.concatenate([y_tr_orig, aug_lbl], axis=0)

        g_cnn = torch.Generator()
        g_cnn.manual_seed(seed)
        tr_loader_cnn = DataLoader(
            TensorDataset(torch.tensor(X_tr_full, dtype=torch.float32), torch.tensor(y_tr_full, dtype=torch.long)),
            batch_size=128, shuffle=True, generator=g_cnn, worker_init_fn=seed_worker,
        )
        cnn = CNNModel(num_classes=10)
        cnn, cnn_hist = train_deep_model(cnn, tr_loader_cnn, va_loader, device, seed, "CNN", seed_dir, save_curves=True)
        va_probs_cnn = predict_track_probs(cnn, va_loader, device)
        te_probs_cnn = predict_track_probs(cnn, te_loader, device)
        np.savez(seed_dir / "cnn_probs.npz", val_probs=va_probs_cnn, test_probs=te_probs_cnn)
        torch.save(cnn.state_dict(), seed_dir / "cnn_best.pth")
        cnn_pred = np.argmax(te_probs_cnn, axis=1)

        set_deterministic(seed)
        g_crnn = torch.Generator()
        g_crnn.manual_seed(seed)
        tr_loader_crnn = DataLoader(
            TensorDataset(torch.tensor(X_tr_full, dtype=torch.float32), torch.tensor(y_tr_full, dtype=torch.long)),
            batch_size=128, shuffle=True, generator=g_crnn, worker_init_fn=seed_worker,
        )
        crnn = CRNNModel(num_classes=10)
        crnn, crnn_hist = train_deep_model(crnn, tr_loader_crnn, va_loader, device, seed, "CRNN", seed_dir, save_curves=True)
        va_probs_crnn = predict_track_probs(crnn, va_loader, device)
        te_probs_crnn = predict_track_probs(crnn, te_loader, device)
        np.savez(seed_dir / "crnn_probs.npz", val_probs=va_probs_crnn, test_probs=te_probs_crnn)
        torch.save(crnn.state_dict(), seed_dir / "crnn_best.pth")
        crnn_pred = np.argmax(te_probs_crnn, axis=1)

        del tr_loader_cnn, tr_loader_crnn, X_tr_full, y_tr_full, aug_norm_full, cnn, crnn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Prob_Averaging (zero fitted meta-parameters)
        te_probs_probavg = (te_probs_xgb + te_probs_cnn + te_probs_crnn) / 3.0
        probavg_pred = np.argmax(te_probs_probavg, axis=1)

        # Validation-fit stacking (kept for direct comparison against OOF stacking)
        base_va = np.concatenate([va_probs_xgb, va_probs_cnn, va_probs_crnn], axis=1)
        base_te = np.concatenate([te_probs_xgb, te_probs_cnn, te_probs_crnn], axis=1)
        base_meta_vf = LogisticRegression(C=1.0, random_state=seed, max_iter=1000)
        base_meta_vf.fit(base_va, y_va_track)
        base_pred_vf = base_meta_vf.predict(base_te)

        aug_va_vf = np.concatenate([base_va, p_va], axis=1)
        aug_te_vf = np.concatenate([base_te, p_te], axis=1)
        sc_vf = StandardScaler()
        aug_meta_vf = LogisticRegression(C=0.5, random_state=seed, max_iter=1000)
        aug_meta_vf.fit(sc_vf.fit_transform(aug_va_vf), y_va_track)
        aug_pred_vf = aug_meta_vf.predict(sc_vf.transform(aug_te_vf))

        # --- Part 2: 3-fold OOF strictly on 688 training tracks ---
        oof_probs_xgb = np.full((len(tr_fns), 10), np.nan, dtype=np.float32)
        oof_probs_cnn = np.full((len(tr_fns), 10), np.nan, dtype=np.float32)
        oof_probs_crnn = np.full((len(tr_fns), 10), np.nan, dtype=np.float32)
        oof_fold_ids = np.full(len(tr_fns), -1, dtype=int)

        for fold_i, (fold_tr_loc, fold_oof_loc) in enumerate(folds):
            fold_t0 = time.time()
            core_tr_loc, inner_va_loc = train_test_split(
                fold_tr_loc,
                test_size=0.15,
                random_state=SPLIT_SEED + fold_i,
                stratify=y_tr_track[fold_tr_loc],
            )
            core_fns = {tr_fns[i] for i in core_tr_loc}
            inner_va_fns = {tr_fns[i] for i in inner_va_loc}
            oof_fns_list = [tr_fns[i] for i in fold_oof_loc]
            oof_fns = set(oof_fns_list)
            assert len(core_fns & inner_va_fns) == 0
            assert len(core_fns & oof_fns) == 0
            assert len(inner_va_fns & oof_fns) == 0
            assert len((core_fns | inner_va_fns | oof_fns) & set(va_fns)) == 0
            assert len((core_fns | inner_va_fns | oof_fns) & set(te_fns)) == 0
            print(
                f"  [Seed {seed} OOF Fold {fold_i+1}/3] core_tr={len(core_fns)}, inner_va={len(inner_va_fns)}, oof_eval={len(oof_fns_list)} (0 val/test overlap)"
            )

            # 2a. Fold XGBoost_3s
            df3s_core = df3s[df3s["base_track"].isin(core_fns)].copy()
            df3s_iva = df3s[df3s["base_track"].isin(inner_va_fns)].copy()
            df3s_oof = df3s[df3s["base_track"].isin(oof_fns)].copy()
            mm_f = MinMaxScaler()
            X_core_3s = mm_f.fit_transform(df3s_core[feat_3s_cols].values)
            y_core_3s = le.transform(df3s_core["label"].values)
            X_iva_3s = mm_f.transform(df3s_iva[feat_3s_cols].values)
            y_iva_3s = le.transform(df3s_iva["label"].values)
            X_oof_3s = mm_f.transform(df3s_oof[feat_3s_cols].values)

            xgb_f = xgb.XGBClassifier(
                early_stopping_rounds=20,
                **xgb3s_best_params,
                random_state=seed,
                eval_metric="mlogloss",
                tree_method="hist",
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_jobs=1,
            )
            xgb_f.fit(X_core_3s, y_core_3s, eval_set=[(X_iva_3s, y_iva_3s)], verbose=False)
            df3s_oof["prob"] = list(xgb_f.predict_proba(X_oof_3s))
            oof_tr_probs = df3s_oof.groupby("base_track")["prob"].apply(lambda x: np.mean(x.tolist(), axis=0))
            oof_probs_xgb[fold_oof_loc] = np.stack([oof_tr_probs[fn] for fn in oof_fns_list])

            # 2b. Fold normalization & augmented training data strictly from core_tr_loc
            core_global_idx = [tr_idx[i] for i in core_tr_loc]
            iva_global_idx = [tr_idx[i] for i in inner_va_loc]
            oof_global_idx = [tr_idx[i] for i in fold_oof_loc]

            f_mean = np.mean(X_specs[core_global_idx], axis=(0, 1, 3), keepdims=True)
            f_std = np.std(X_specs[core_global_idx], axis=(0, 1, 3), keepdims=True) + 1e-6
            f_mean_flat = f_mean.reshape(1, 128, 1)
            f_std_flat = f_std.reshape(1, 128, 1)

            X_f_orig = ((X_specs[core_global_idx] - f_mean) / f_std).reshape(-1, 1, 128, 130)
            y_f_orig = np.repeat(y_tr_track[core_tr_loc], 10)
            aug_f_raw = np.concatenate([aug_specs_by_track[i] for i in core_tr_loc], axis=0)
            aug_f_norm = ((aug_f_raw - f_mean_flat) / f_std_flat)[:, np.newaxis, :, :]
            y_f_aug = np.concatenate([aug_lbl_by_track[i] for i in core_tr_loc], axis=0)
            X_f_tr = np.concatenate([X_f_orig, aug_f_norm], axis=0)
            y_f_tr = np.concatenate([y_f_orig, y_f_aug], axis=0)

            X_f_iva = torch.tensor(((X_specs[iva_global_idx] - f_mean) / f_std).reshape(-1, 1, 128, 130), dtype=torch.float32)
            y_f_iva = torch.tensor(np.repeat(y_tr_track[inner_va_loc], 10), dtype=torch.long)
            X_f_oof = torch.tensor(((X_specs[oof_global_idx] - f_mean) / f_std).reshape(-1, 1, 128, 130), dtype=torch.float32)
            y_f_oof = torch.tensor(np.repeat(y_tr_track[fold_oof_loc], 10), dtype=torch.long)

            iva_loader = DataLoader(TensorDataset(X_f_iva, y_f_iva), batch_size=128, shuffle=False)
            oof_loader = DataLoader(TensorDataset(X_f_oof, y_f_oof), batch_size=128, shuffle=False)

            fold_seed = seed * 10 + fold_i + 1
            set_deterministic(fold_seed)
            g_f1 = torch.Generator()
            g_f1.manual_seed(fold_seed)
            f_tr_loader1 = DataLoader(
                TensorDataset(torch.tensor(X_f_tr, dtype=torch.float32), torch.tensor(y_f_tr, dtype=torch.long)),
                batch_size=128, shuffle=True, generator=g_f1, worker_init_fn=seed_worker,
            )
            cnn_f = CNNModel(num_classes=10)
            cnn_f, _ = train_deep_model(cnn_f, f_tr_loader1, iva_loader, device, fold_seed, f"CNN_OOF_f{fold_i+1}", seed_dir, save_curves=False)
            oof_probs_cnn[fold_oof_loc] = predict_track_probs(cnn_f, oof_loader, device)

            set_deterministic(fold_seed)
            g_f2 = torch.Generator()
            g_f2.manual_seed(fold_seed)
            f_tr_loader2 = DataLoader(
                TensorDataset(torch.tensor(X_f_tr, dtype=torch.float32), torch.tensor(y_f_tr, dtype=torch.long)),
                batch_size=128, shuffle=True, generator=g_f2, worker_init_fn=seed_worker,
            )
            crnn_f = CRNNModel(num_classes=10)
            crnn_f, _ = train_deep_model(crnn_f, f_tr_loader2, iva_loader, device, fold_seed, f"CRNN_OOF_f{fold_i+1}", seed_dir, save_curves=False)
            oof_probs_crnn[fold_oof_loc] = predict_track_probs(crnn_f, oof_loader, device)
            oof_fold_ids[fold_oof_loc] = fold_i

            print(f"  [Seed {seed} OOF Fold {fold_i+1}/3 Finished ({time.time()-fold_t0:.1f}s)]")
            del f_tr_loader1, f_tr_loader2, iva_loader, oof_loader, X_f_tr, y_f_tr, X_f_orig, aug_f_norm, X_f_iva, X_f_oof, cnn_f, crnn_f
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        assert not np.any(np.isnan(oof_probs_xgb))
        assert not np.any(np.isnan(oof_probs_cnn))
        assert not np.any(np.isnan(oof_probs_crnn))
        assert np.all(oof_fold_ids >= 0)
        np.savez(
            seed_dir / "oof_probs.npz",
            xgb3s_oof=oof_probs_xgb,
            cnn_oof=oof_probs_cnn,
            crnn_oof=oof_probs_crnn,
            y_tr_track=y_tr_track,
            oof_fold_ids=oof_fold_ids,
        )

        # Fit OOF meta-learners strictly on 688 OOF predictions
        base_oof_tr = np.concatenate([oof_probs_xgb, oof_probs_cnn, oof_probs_crnn], axis=1)
        base_meta_oof = LogisticRegression(C=1.0, random_state=seed, max_iter=1000)
        base_meta_oof.fit(base_oof_tr, y_tr_track)
        base_pred_oof = base_meta_oof.predict(base_te)

        aug_oof_tr = np.concatenate([base_oof_tr, p_tr], axis=1)
        sc_oof = StandardScaler()
        aug_meta_oof = LogisticRegression(C=0.5, random_state=seed, max_iter=1000)
        aug_meta_oof.fit(sc_oof.fit_transform(aug_oof_tr), y_tr_track)
        aug_pred_oof = aug_meta_oof.predict(sc_oof.transform(aug_te_vf))

        # Update metrics.json cleanly for this seed immediately
        for mname, preds, ep_cnt in [
            ("CNN", cnn_pred, len(cnn_hist["train_loss"])),
            ("CRNN", crnn_pred, len(crnn_hist["train_loss"])),
            ("Prob_Averaging", probavg_pred, None),
            ("Base_Stacking", base_pred_vf, None),
            ("Augmented_Stacking", aug_pred_vf, None),
            ("Base_Stacking_OOF", base_pred_oof, None),
            ("Augmented_Stacking_OOF", aug_pred_oof, None),
        ]:
            seed_metrics["models"][mname] = compute_metrics_dict(y_te_track, preds, class_names)
            if ep_cnt is not None:
                seed_metrics["models"][mname]["epochs_run"] = ep_cnt
            seed_metrics["predictions"][mname] = preds.tolist()
            save_confusion_matrix_artifacts(y_te_track, preds, class_names, seed_dir, mname)

        save_confusion_matrix_artifacts(y_te_track, base_pred_oof, class_names, seed_dir, "primary_base_stacking_oof")
        seed_elapsed = time.time() - seed_t0
        seed_metrics["oof_stage_elapsed_sec"] = round(seed_elapsed, 2)
        with open(seed_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(seed_metrics, f, indent=2)

        with open(seed_dir / "classification_report.txt", "a", encoding="utf-8") as f:
            for mname, preds in [
                ("Prob_Averaging (XGB3s + CNN + CRNN)", probavg_pred),
                ("Base_Stacking_OOF (3-fold OOF on 688 train tracks)", base_pred_oof),
                ("Augmented_Stacking_OOF (3-fold OOF on 688 train tracks)", aug_pred_oof),
            ]:
                f.write(
                    f"\n--- {mname} ---\n{classification_report(y_te_track, preds, target_names=class_names, zero_division=0)}"
                )

        print(
            f"Seed {seed} OOF & Prob_Avg Complete ({seed_elapsed:.1f}s): "
            f"CNN={seed_metrics['models']['CNN']['accuracy']*100:.2f}% | "
            f"CRNN={seed_metrics['models']['CRNN']['accuracy']*100:.2f}% | "
            f"Prob_Avg={seed_metrics['models']['Prob_Averaging']['accuracy']*100:.2f}% | "
            f"ValFit_Stack={seed_metrics['models']['Base_Stacking']['accuracy']*100:.2f}% | "
            f"OOF_Base_Stack={seed_metrics['models']['Base_Stacking_OOF']['accuracy']*100:.2f}% | "
            f"OOF_Aug_Stack={seed_metrics['models']['Augmented_Stacking_OOF']['accuracy']*100:.2f}%"
        )


def compute_summary_and_stats(split_data):
    """Aggregate mean ± std across seeds and compute 95% bootstrap CIs + McNemar test."""
    le = LabelEncoder()
    le.fit(sorted(split_data["per_class_counts"]["train"].keys()))
    df30 = pd.read_csv(CSV_30S_PATH).set_index("filename")
    y_te = le.transform(df30.loc[split_data["test_tracks"], "label"].values)

    per_seed_data = {}
    all_model_names = []
    for seed in SEEDS:
        mpath = RESULTS_DIR / f"seed_{seed}" / "metrics.json"
        if mpath.exists():
            with open(mpath, "r", encoding="utf-8") as f:
                per_seed_data[seed] = json.load(f)
            for m in per_seed_data[seed]["models"].keys():
                if m not in all_model_names:
                    all_model_names.append(m)

    summary_models = {}
    bootstrap_and_mcnemar = {"bootstrap_95_ci": {}, "mcnemar_aug_vs_base_stacking": {}}

    rng = np.random.RandomState(SPLIT_SEED)
    n_test = len(y_te)

    for m in all_model_names:
        accs, f1s, precs, recs = [], [], [], []
        seed_vals = {}
        pooled_correct = []

        for seed in SEEDS:
            if seed in per_seed_data and m in per_seed_data[seed]["models"]:
                md = per_seed_data[seed]["models"][m]
                accs.append(md["accuracy"])
                f1s.append(md["macro_f1"])
                precs.append(md["macro_precision"])
                recs.append(md["macro_recall"])
                seed_vals[f"seed_{seed}"] = {
                    "accuracy": md["accuracy"],
                    "macro_f1": md["macro_f1"],
                }
                preds = np.array(per_seed_data[seed]["predictions"][m])
                correct_vec = (preds == y_te).astype(float)
                pooled_correct.append(correct_vec)

                # Per-seed bootstrap 95% CI
                boot_accs = []
                for _ in range(2000):
                    idx = rng.randint(0, n_test, size=n_test)
                    boot_accs.append(float(correct_vec[idx].mean()))
                bootstrap_and_mcnemar.setdefault("per_seed_bootstrap_95_ci", {}).setdefault(m, {})[
                    f"seed_{seed}"
                ] = {
                    "accuracy": float(correct_vec.mean()),
                    "ci_95_low": float(np.percentile(boot_accs, 2.5)),
                    "ci_95_high": float(np.percentile(boot_accs, 97.5)),
                }

        summary_models[m] = {
            "n_seeds": len(accs),
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "macro_precision_mean": float(np.mean(precs)),
            "macro_recall_mean": float(np.mean(recs)),
            "per_seed": seed_vals,
        }

        # Cluster-bootstrap across tracks (averaging correctness across seeds per track)
        track_mean_correct = np.mean(pooled_correct, axis=0)
        boot_mean = []
        for _ in range(2000):
            idx = rng.randint(0, n_test, size=n_test)
            boot_mean.append(float(track_mean_correct[idx].mean()))
        bootstrap_and_mcnemar["bootstrap_95_ci"][m] = {
            "mean_accuracy": float(track_mean_correct.mean()),
            "ci_95_low": float(np.percentile(boot_mean, 2.5)),
            "ci_95_high": float(np.percentile(boot_mean, 97.5)),
            "n_test_tracks": n_test,
            "n_bootstrap": 2000,
        }

    # McNemar paired tests: Augmented_Stacking vs Base_Stacking AND all model pairs per seed
    bootstrap_and_mcnemar["mcnemar_all_pairs"] = {}
    for seed in SEEDS:
        if seed not in per_seed_data:
            continue
        preds_dict = per_seed_data[seed]["predictions"]
        models_in_seed = [m for m in all_model_names if m in preds_dict]
        seed_pairs = {}
        for i in range(len(models_in_seed)):
            for j in range(i + 1, len(models_in_seed)):
                m1, m2 = models_in_seed[i], models_in_seed[j]
                c1 = np.array(preds_dict[m1]) == y_te
                c2 = np.array(preds_dict[m2]) == y_te
                n11 = int(np.sum(c1 & c2))
                n10 = int(np.sum(c1 & (~c2)))
                n01 = int(np.sum((~c1) & c2))
                n00 = int(np.sum((~c1) & (~c2)))
                disc = n10 + n01
                exact_p = 1.0 if disc == 0 else float(scipy.stats.binomtest(min(n10, n01), disc, 0.5).pvalue)
                seed_pairs[f"{m1}__vs__{m2}"] = {
                    "model_1": m1,
                    "model_2": m2,
                    "acc_1": float(c1.mean()),
                    "acc_2": float(c2.mean()),
                    "both_correct_n11": n11,
                    "m1_only_correct_n10": n10,
                    "m2_only_correct_n01": n01,
                    "both_wrong_n00": n00,
                    "exact_two_sided_p": exact_p,
                }
        bootstrap_and_mcnemar["mcnemar_all_pairs"][f"seed_{seed}"] = seed_pairs

        if "Augmented_Stacking" in preds_dict and "Base_Stacking" in preds_dict:
            p_aug = np.array(preds_dict["Augmented_Stacking"]) == y_te
            p_base = np.array(preds_dict["Base_Stacking"]) == y_te
            n11 = int(np.sum(p_aug & p_base))
            n10 = int(np.sum(p_aug & (~p_base)))
            n01 = int(np.sum((~p_aug) & p_base))
            n00 = int(np.sum((~p_aug) & (~p_base)))
            disc = n10 + n01
            exact_p = 1.0 if disc == 0 else float(scipy.stats.binomtest(min(n10, n01), disc, 0.5).pvalue)
            bootstrap_and_mcnemar["mcnemar_aug_vs_base_stacking"][f"seed_{seed}"] = {
                "aug_acc": float(p_aug.mean()),
                "base_acc": float(p_base.mean()),
                "both_correct_n11": n11,
                "aug_only_correct_n10": n10,
                "base_only_correct_n01": n01,
                "both_wrong_n00": n00,
                "exact_two_sided_p": exact_p,
            }

    # Aggregate ROAR across seeds
    roar_runs = [per_seed_data[s]["roar"] for s in SEEDS if s in per_seed_data and "roar" in per_seed_data[s]]
    roar_summary = {}
    if roar_runs:
        roar_summary = {
            "steps_pct": roar_runs[0]["steps_pct"],
            "shap_deletion_mean": np.mean([r["shap_deletion_accs"] for r in roar_runs], axis=0).tolist(),
            "shap_deletion_std": np.std([r["shap_deletion_accs"] for r in roar_runs], axis=0, ddof=1).tolist()
            if len(roar_runs) > 1
            else [0.0] * len(roar_runs[0]["steps_pct"]),
            "shap_insertion_mean": np.mean([r["shap_insertion_accs"] for r in roar_runs], axis=0).tolist(),
            "shap_insertion_std": np.std([r["shap_insertion_accs"] for r in roar_runs], axis=0, ddof=1).tolist()
            if len(roar_runs) > 1
            else [0.0] * len(roar_runs[0]["steps_pct"]),
            "random_deletion_mean": np.mean([r["random_deletion_mean"] for r in roar_runs], axis=0).tolist(),
            "random_insertion_mean": np.mean([r["random_insertion_mean"] for r in roar_runs], axis=0).tolist(),
        }

    summary_out = {
        "seeds": SEEDS,
        "test_set_size": n_test,
        "models": summary_models,
        "roar": roar_summary,
    }
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    with open(RESULTS_DIR / "mcnemar_or_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_and_mcnemar, f, indent=2)
    return summary_out, bootstrap_and_mcnemar


def write_config_json(cleaning_report, split_data, hw):
    git_info = get_git_info()
    config = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "GTZAN single-label 10-genre classification only (Jamendo, MTAT, MidLevelVGGish excluded)",
        "git": git_info,
        "library_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "xgboost": xgb.__version__,
            "shap": shap.__version__,
            "scikit_learn": sklearn.__version__,
            "librosa": librosa.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "dataset": {
            "name": "GTZAN (cleaned)",
            "cleaned_tracks": cleaning_report["cleaned_track_count"],
            "removed_tracks": cleaning_report["removed_count_from_csv"],
            "split_seed": SPLIT_SEED,
            "split_sizes": split_data["track_counts"],
            "segment_3s_counts": split_data["segment_3s_counts"],
        },
        "features": {
            "tabular_30s_base_count": 57,
            "hand_crafted_acoustic_ratio_features": HAND_CRAFTED_RATIO_NAMES,
            "mlp_feature_count": 64,
            "spectrogram_params": {"sr": 22050, "segment_sec": 3.0, "n_fft": 2048, "hop_length": 512, "n_mels": 128},
            "augmentation_train_only": {"pitch_shift_semitones": [-2, 2], "time_stretch_rate": [0.9, 1.1], "spec_augment": {"freq_mask_max": 15, "time_mask_max": 15}},
        },
        "hyperparameters": {
            "Logistic_Regression": {"max_iter": 1000, "scaler": "MinMaxScaler"},
            "Random_Forest": {"n_estimators": 100, "scaler": "MinMaxScaler"},
            "XGBoost_30s": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05, "scaler": "StandardScaler"},
            "XGBoost_3s": {"search": "RandomizedSearchCV(n_iter=10, cv=3, scoring=f1_macro)", "early_stopping_rounds": 20, "scaler": "MinMaxScaler"},
            "AcousticRatio_MLP": {"lr": 0.001, "weight_decay": 1e-3, "batch_size": 32, "max_epochs": 50, "early_stop_patience": 15, "scaler": "StandardScaler"},
            "CNN": {"lr": 3e-4, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 50, "early_stop_patience": 15, "label_smoothing": 0.1},
            "CRNN": {"lr": 3e-4, "weight_decay": 1e-4, "batch_size": 128, "max_epochs": 50, "early_stop_patience": 15, "label_smoothing": 0.1},
            "Prob_Averaging": {"rule": "mean(XGBoost_3s, CNN, CRNN) track probs", "fitted_meta_params": 0},
            "Base_Stacking": {"meta_learner": "LogisticRegression(C=1.0)", "inputs": 30},
            "Augmented_Stacking": {"meta_learner": "StandardScaler + LogisticRegression(C=0.5)", "inputs": 37},
            "Base_Stacking_OOF": {"meta_learner": "LogisticRegression(C=1.0)", "inputs": 30, "oof_folds": 3},
            "Augmented_Stacking_OOF": {"meta_learner": "StandardScaler + LogisticRegression(C=0.5)", "inputs": 37, "oof_folds": 3},
        },
        "stacking_protocol": "Base_Stacking / Augmented_Stacking fit on validation set (not OOF); Base_Stacking_OOF / Augmented_Stacking_OOF fit on 3-fold stratified OOF training predictions (688 train tracks; inner 15% core-train holdout for fold early stopping; 0 val/test tracks touched)",
        "roar_scope": "SHAP ranking computed on training set of tabular XGBoost (57 base features, max_depth=4); ROAR retraining uses max_depth=4 everywhere, evaluated on test set vs 1-permutation-per-seed random feature-ranking baseline (3 across seeds)",
        "seeds": SEEDS,
        "determinism": {
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "dataloader_generator_seeded": True,
            "remaining_nondeterminism": "PyTorch AdaptiveAvgPool/LSTM backward and XGBoost CUDA hist reductions may exhibit minor floating-point nondeterminism on GPU without torch.use_deterministic_algorithms(True).",
        },
        "hardware_device": hw["gpu_name"],
    }
    with open(RESULTS_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "tabular", "deep", "oof"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "deep":
        log_file = RESULTS_DIR / "deep_log.txt"
        append_log = args.seeds != [42] and log_file.exists()
    elif args.stage == "oof":
        log_file = RESULTS_DIR / "oof_log.txt"
        append_log = args.seeds != [42] and log_file.exists()
    else:
        log_file = RESULTS_DIR / "run_log.txt"
        append_log = False
    tee = TeeLogger(log_file, append=append_log)
    sys.stdout = tee

    try:
        print(f"=== GTZAN Phase 3 Pipeline Started (stage={args.stage}, seeds={args.seeds}) ===")
        hw = collect_hardware_info()
        with open(RESULTS_DIR / "hardware.json", "w", encoding="utf-8") as f:
            json.dump(hw, f, indent=2)

        cleaning_report = build_cleaned_dataset()
        split_data = build_unified_split(cleaning_report)
        save_params_json()
        write_config_json(cleaning_report, split_data, hw)

        if args.stage in ("all", "tabular"):
            run_tabular_stage(split_data)

        if args.stage in ("all", "deep"):
            run_deep_and_stacking_stage(cleaning_report, split_data, seeds_to_run=args.seeds)

        if args.stage == "oof":
            run_oof_and_prob_avg_stage(cleaning_report, split_data, seeds_to_run=args.seeds)

        compute_summary_and_stats(split_data)
        print(f"\n=== Pipeline Stage '{args.stage}' (seeds={args.seeds}) Finished Successfully ===")
    finally:
        sys.stdout = tee.terminal
        tee.close()


if __name__ == "__main__":
    main()
