"""NIRスペクトルの前処理関数群。

散乱補正（SNV, MSC, Detrend）、微分・平滑化（Savitzky-Golay）、
正規化（MinMax, Vector, Area）を提供する。

全クラスは sklearn 風の fit/transform/fit_transform インターフェースを持つ。
MSC のみ fit 時に基準スペクトル（train平均）を保持するため、
CV内では必ず fold ごとに fit → transform すること。

使い方:
    from src.preprocess import SNV, SavitzkyGolay

    snv = SNV()
    sg = SavitzkyGolay(window_length=11, polyorder=2, deriv=2)

    X_train_pp = sg.fit_transform(snv.fit_transform(X_train))
    X_val_pp = sg.transform(snv.transform(X_val))

注意:
    SNVはベースライン強度を除去する。ベースライン強度自体が含水率情報を
    持つ可能性があるため（EDA報告参照）、SNVなしも必ず比較すること。
"""

import numpy as np
from scipy.signal import savgol_filter


# --- 散乱補正 ---

class SNV:
    """Standard Normal Variate。

    各スペクトルを自身の平均/標準偏差で標準化し、
    散乱や粒子径の違いによるベースライン変動を補正する。
    スペクトルごとに独立な処理のため fit は状態を持たない。
    """

    def fit(self, X):
        return self

    def transform(self, X):
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True)
        std = np.where(std == 0, 1.0, std)
        return (X - mean) / std

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MSC:
    """Multiplicative Scatter Correction。

    fit 時に基準スペクトル（全スペクトルの平均）を保持し、
    各スペクトルを基準に対する線形回帰で補正する。

    CV内では fold ごとに fit(X_train) → transform(X_val) すること。
    fit せずに transform すると RuntimeError。
    """

    def __init__(self):
        self.reference_spectrum = None

    def fit(self, X):
        self.reference_spectrum = X.mean(axis=0)
        return self

    def transform(self, X):
        X_corrected = np.zeros_like(X)
        for i in range(X.shape[0]):
            coef = np.polyfit(self.reference_spectrum, X[i, :], deg=1)
            X_corrected[i, :] = (X[i, :] - coef[1]) / coef[0]
        return X_corrected

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class Detrend:
    """多項式ベースラインのトレンド除去。

    各スペクトルに多項式（デフォルト2次）をフィットし差し引くことで、
    ベースラインの傾きや湾曲を除去する。

    Args:
        order: 多項式の次数。デフォルト2（2次曲線）。
    """

    def __init__(self, order: int = 2):
        self.order = order

    def fit(self, X):
        return self

    def transform(self, X):
        n_points = X.shape[1]
        x_axis = np.arange(n_points)
        X_detrended = np.zeros_like(X)
        for i in range(X.shape[0]):
            coef = np.polyfit(x_axis, X[i, :], deg=self.order)
            trend = np.polyval(coef, x_axis)
            X_detrended[i, :] = X[i, :] - trend
        return X_detrended

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# --- 微分・平滑化 ---

class SavitzkyGolay:
    """Savitzky-Golayフィルタ（平滑化 + 微分）。

    局所多項式フィットによる平滑化および微分処理。
    NIR分光法で最も標準的な前処理手法。

    Args:
        window_length: 窓幅（奇数）。大きいほど平滑化が強い。デフォルト11。
        polyorder: 多項式次数。通常2 or 3。デフォルト2。
        deriv: 微分次数。0=平滑化のみ, 1=1次微分, 2=2次微分。デフォルト2。

    典型的な組み合わせ:
        SG2: SavitzkyGolay(11, 2, 2)  — 2次微分（ベースライン除去+ピーク強調）
        SG1: SavitzkyGolay(11, 2, 1)  — 1次微分（傾き変化の強調）
        平滑化のみ: SavitzkyGolay(11, 2, 0)
    """

    def __init__(self, window_length: int = 11, polyorder: int = 2, deriv: int = 2):
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X):
        return self

    def transform(self, X):
        return savgol_filter(
            X, window_length=self.window_length,
            polyorder=self.polyorder, deriv=self.deriv, axis=1,
        )

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# --- 正規化 ---

class MinMaxNorm:
    """各スペクトルを[0, 1]に正規化。スペクトルごとに独立。"""

    def fit(self, X):
        return self

    def transform(self, X):
        mins = X.min(axis=1, keepdims=True)
        maxs = X.max(axis=1, keepdims=True)
        ranges = np.where((maxs - mins) == 0, 1.0, maxs - mins)
        return (X - mins) / ranges

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class VectorNorm:
    """各スペクトルをL2ノルムで正規化。スペクトルごとに独立。"""

    def fit(self, X):
        return self

    def transform(self, X):
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return X / norms

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class AreaNorm:
    """各スペクトルの面積(絶対値の合計)が1になるよう正規化。スペクトルごとに独立。"""

    def fit(self, X):
        return self

    def transform(self, X):
        areas = np.abs(X).sum(axis=1, keepdims=True)
        areas = np.where(areas == 0, 1.0, areas)
        return X / areas

    def fit_transform(self, X):
        return self.fit(X).transform(X)
