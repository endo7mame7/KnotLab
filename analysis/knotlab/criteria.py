"""破断判定（仕様書「破断判定」節）。解析中に要素は消さず、後処理で判定する。

A. 最大軸ひずみ   : 表面ひずみ = SE1 + |κ| d/2 ≥ 破断伸度        （梁・ソリッド共通）
B. 張力＋曲げ     : 円形断面の全塑性の相互作用 (n, m) が破壊曲線に達する  （梁のみ）
                    n = N/(σu A)、m = |M|/M_u、M_u = σu d³/6。破壊曲線は中立軸の位置 θ で
                    n = (2θ + sin 2θ)/π、m = cos³θ（θ ∈ [0, π/2]）。利用率は (n, m) を原点から
                    放射状に伸ばして曲線に当たる倍率の逆数（直線引張では n と一致）。
                    以前の弾性式 n + M(d/2)/I/σu は、M_p で頭打ちの曲げに弾性の断面係数を掛けるため
                    表面応力を形状係数 1.7 倍に見積もり、曲げ降伏した要素は張力 13% で「破断」になっていた
C. 相当応力       : Mises ≥ σu                                    （ソリッドのみ、未実装）

DER（rod/run.py）の出力では、SK1 は締め込み後からの弾性曲率（曲率の大きさ − くせ）の変化、
SM1 = min(EI·SK1, M_p)。引張中に塑性で曲がっていく分は数えない（ユーザー了承の案2）。
巻き付き部の曲率半径は ≈ 線径なので、曲率そのもので判定すると締め込んだだけで「破断」になるため。

判定は**荷重経路上の要素**だけで見る（ユーザー了承）：軸力 SF1 がその時点の引張荷重の LOAD_PATH_RATIO
（50%）以上の要素。荷重をほとんど受けない端糸などが曲げ直されても、仕掛けとしては切れないため。
パロマーの二つ折り部のように2本で荷重を分け合う所は、それぞれ約 50% を受けるので荷重経路に入る。

各基準について「最初にどこかの要素が 1 に達したときの引張荷重」を破断荷重とし、
その要素を破断位置とする。フレーム間は線形補間。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .lines import Line


@dataclass
class Break:
    criterion: str
    load_n: float | None          # 破断荷重（基準に達しなければ None）
    element_index: int | None     # 要素の並び（0 始まり）でのインデックス
    frame: float | None           # 補間したフレーム位置（小数）


LOAD_PATH_RATIO = 0.5


def load_path_mask(fr: dict, ratio: float = LOAD_PATH_RATIO) -> np.ndarray:
    """荷重経路上の要素（軸力 ≥ ratio × 引張荷重）。引張荷重が 0 のフレームは全要素を対象にする。"""
    sf = np.asarray(fr["SF1"], float)
    load = abs(float(fr.get("pullRF1", 0.0)))
    if load <= 0:
        return np.ones_like(sf, bool)
    return sf >= ratio * load


def _raw_utilization_a(fr: dict, line: Line) -> np.ndarray:
    se1 = np.asarray(fr["SE1"])
    kappa = np.hypot(np.asarray(fr["SK1"]), np.asarray(fr["SK2"]))
    return (se1 + kappa * line.diameter / 2) / line.material.failure_strain


def _theta_of_n(n: np.ndarray) -> np.ndarray:
    """n = (2θ + sin 2θ)/π を θ ∈ [0, π/2] について解く（n は 0..1 に切る。二分法）。"""
    n = np.clip(n, 0.0, 1.0)
    lo, hi = np.zeros_like(n), np.full_like(n, math.pi / 2)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        big = (2 * mid + np.sin(2 * mid)) / math.pi > n
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
    return 0.5 * (lo + hi)


def plastic_interaction_utilization(n: np.ndarray, m: np.ndarray) -> np.ndarray:
    """円形断面の全塑性の相互作用曲線に対する利用率 u：(n/u, m/u) が曲線上に乗る u。"""
    n = np.abs(np.asarray(n, float))
    m = np.abs(np.asarray(m, float))
    # g(λ) = λm − cos³θ(λn) は λ について単調増加。λ=1/u を二分法で求める
    lo = np.zeros_like(n)
    hi = 1.0 / np.maximum(np.maximum(n, m), 1e-12)   # n または m だけで曲線に届く倍率
    for _ in range(50):
        lam = 0.5 * (lo + hi)
        over = lam * m >= np.cos(_theta_of_n(lam * n)) ** 3
        over |= lam * n >= 1.0
        hi = np.where(over, lam, hi)
        lo = np.where(over, lo, lam)
    return 1.0 / (0.5 * (lo + hi))


def _raw_utilization_b(fr: dict, line: Line) -> np.ndarray:
    d = line.diameter
    area = math.pi * d ** 2 / 4
    su = line.tensile_strength_mpa
    n = np.asarray(fr["SF1"], float) / (su * area)
    m = np.hypot(np.asarray(fr["SM1"]), np.asarray(fr["SM2"])) / (su * d ** 3 / 6)
    return plastic_interaction_utilization(n, m)


def utilization_a(fr: dict, line: Line) -> np.ndarray:
    """判定 A の利用率（荷重経路外の要素は 0）。"""
    return np.where(load_path_mask(fr), _raw_utilization_a(fr, line), 0.0)


def utilization_b(fr: dict, line: Line) -> np.ndarray:
    """判定 B の利用率（荷重経路外の要素は 0）。"""
    return np.where(load_path_mask(fr), _raw_utilization_b(fr, line), 0.0)


CRITERIA = {"A": utilization_a, "B": utilization_b}


def find_break(frames: list[dict], line: Line, criterion: str) -> Break:
    fn = CRITERIA[criterion]
    prev_u, prev_load = None, None
    for k, fr in enumerate(frames):
        u = fn(fr, line)
        load = abs(float(fr["pullRF1"]))
        i = int(np.argmax(u))
        if u[i] >= 1.0:
            if prev_u is None:
                return Break(criterion, load, i, float(k))
            # 線形補間：要素 i の利用率が 1 になる位置
            u0, u1 = float(prev_u[i]), float(u[i])
            w = 1.0 if u1 == u0 else (1.0 - u0) / (u1 - u0)
            w = min(max(w, 0.0), 1.0)
            return Break(criterion, prev_load + w * (load - prev_load), i, k - 1 + w)
        prev_u, prev_load = u, load
    return Break(criterion, None, None, None)


def efficiency(knot_break: Break, straight_break: Break) -> float | None:
    if knot_break.load_n is None or not straight_break.load_n:
        return None
    return knot_break.load_n / straight_break.load_n
