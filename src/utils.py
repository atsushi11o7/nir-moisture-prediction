"""ユーティリティ: 評価指標、シード固定、提出ファイル生成。

使い方:
    from src.utils import set_seed, calc_all_metrics, create_submission

    set_seed(42)
    metrics = calc_all_metrics(y_true, y_pred)
    print(f"RMSE: {metrics['rmse']:.2f}, R²: {metrics['r2']:.3f}")

    create_submission(test_pred, data["sample_sub"], name="ridge_snv")
"""

import random
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# --- 評価指標 ---

def calc_rmse(y_true, y_pred):
    """RMSE（コンペの評価指標）。"""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calc_r2(y_true, y_pred):
    """決定係数 R²。"""
    return r2_score(y_true, y_pred)


def calc_mae(y_true, y_pred):
    """MAE（外れ値に頑健な補助指標）。"""
    return mean_absolute_error(y_true, y_pred)


def calc_rpd(y_true, y_pred):
    """RPD (Ratio of Performance to Deviation)。

    ケモメトリクスで頻用される指標。
    RPD > 3: 優秀, 2-3: 実用的, < 2: スクリーニング用途。
    """
    rmse = calc_rmse(y_true, y_pred)
    return np.std(y_true) / rmse if rmse > 0 else float("inf")


def calc_all_metrics(y_true, y_pred):
    """RMSE, R², MAE, RPDを一括計算して辞書で返す。"""
    return {
        "rmse": calc_rmse(y_true, y_pred),
        "r2": calc_r2(y_true, y_pred),
        "mae": calc_mae(y_true, y_pred),
        "rpd": calc_rpd(y_true, y_pred),
    }


# --- シード ---

def set_seed(seed: int = 42):
    """再現性確保のため全乱数シードを固定。PyTorchがあればそちらも固定する。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# --- 提出ファイル ---

def create_submission(predictions, sample_sub, name="submission", output_dir="submissions"):
    """SIGNATE提出用CSVを生成する。

    ヘッダなし・2列（sample_number, 予測値）のフォーマット。
    予測値は0以上にclipされる（含水率の物理制約）。

    Args:
        predictions: テストデータの予測値 (550,)。
        sample_sub: load_data()で得たsample_sub DataFrame。
        name: ファイル名に含める識別子（例: "ridge_snv"）。
        output_dir: 保存先ディレクトリ。デフォルト "submissions"。

    Returns:
        保存先ファイルパス（str）。
    """
    sub = sample_sub.copy()
    sub.iloc[:, 1] = np.clip(predictions, 0, None).astype(float)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sub_{name}_{timestamp}.csv"

    save_path = Path(output_dir) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(save_path, index=False, header=False)

    print(f"Submission saved: {save_path}")
    return str(save_path)
