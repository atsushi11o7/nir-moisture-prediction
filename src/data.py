"""データ読み込み・CV分割

SIGNATE「近赤外研究会 スペクトル分析チャレンジ」用のデータ読み込みとCV戦略。

データ構造:
    Train: 1322行 × 1559列（13樹種）、Shift_JIS
    Test:  550行 × 1558列（6樹種、Trainと完全に異なる）

    カラム: sample number, species number, 樹種, 含水率(Trainのみ),
            スペクトル1555波数点 (9993.77〜3999.82 cm⁻¹)

使い方:
    from src.data import load_data, group_kfold

    data = load_data()
    X_train, y_train = data["X_train"], data["y_train"]
    cv = group_kfold(n_splits=5)
    for train_idx, val_idx in cv.split(X_train, y_train, data["groups"]):
        ...
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

# カラム定義
COL_SAMPLE_ID = "sample number"
COL_SPECIES_NUM = "species number"
COL_SPECIES_NAME = "樹種"
COL_TARGET = "含水率"
ENCODING = "shift_jis"

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_data(data_dir: Path = DATA_DIR) -> dict:
    """コンペデータを読み込み、構造化して返す。

    Args:
        data_dir: train.csv, test.csv, sample_submit.csv が置かれたディレクトリ。
                  デフォルトは data/raw/。

    Returns:
        dict with keys:
            X_train:     np.ndarray (1322, 1555) スペクトル行列
            y_train:     np.ndarray (1322,) 含水率
            groups:      np.ndarray (1322,) species number（CV分割用）
            X_test:      np.ndarray (550, 1555) テストスペクトル
            wavenumbers: np.ndarray (1555,) 波数配列 (cm⁻¹)
            train_meta:  DataFrame  sample number, species number, 樹種
            test_meta:   DataFrame  sample number, species number, 樹種
            sample_sub:  DataFrame  提出用テンプレート
    """
    train_df = pd.read_csv(data_dir / "train.csv", encoding=ENCODING)
    test_df = pd.read_csv(data_dir / "test.csv", encoding=ENCODING)
    sample_sub = pd.read_csv(
        data_dir / "sample_submit.csv",
        encoding=ENCODING,
        header=None,
        names=["sample_number", COL_TARGET],
    )

    non_spectral = [COL_SAMPLE_ID, COL_SPECIES_NUM, COL_SPECIES_NAME, COL_TARGET]
    spectral_cols = [c for c in train_df.columns if c not in non_spectral]

    X_train = train_df[spectral_cols].values.astype(np.float64)
    X_test = test_df[spectral_cols].values.astype(np.float64)
    y_train = train_df[COL_TARGET].values.astype(np.float64)
    wavenumbers = np.array([float(c) for c in spectral_cols])
    groups = train_df[COL_SPECIES_NUM].values

    train_meta = train_df[[COL_SAMPLE_ID, COL_SPECIES_NUM, COL_SPECIES_NAME]].copy()
    test_meta = test_df[[COL_SAMPLE_ID, COL_SPECIES_NUM, COL_SPECIES_NAME]].copy()

    return {
        "X_train": X_train,
        "y_train": y_train,
        "groups": groups,
        "X_test": X_test,
        "wavenumbers": wavenumbers,
        "train_meta": train_meta,
        "test_meta": test_meta,
        "sample_sub": sample_sub,
    }


def group_kfold(n_splits: int = 5):
    """species number単位のGroupKFold。

    n_splits=5で約2〜3樹種ずつバリデーションに回る。
    通常のKFoldは同一樹種がtrain/valに分かれるため樹種リークが発生する。

    使い方:
        cv = group_kfold(n_splits=5)
        for train_idx, val_idx in cv.split(X, y, groups):
            ...
    """
    return GroupKFold(n_splits=n_splits)


def leave_one_species_out():
    """1樹種ずつバリデーション（13-fold、最も厳しい評価）。

    使い方:
        cv = leave_one_species_out()
        for train_idx, val_idx in cv.split(X, y, groups):
            ...
    """
    return LeaveOneGroupOut()
