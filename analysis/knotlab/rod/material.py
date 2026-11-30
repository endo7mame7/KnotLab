"""ロッドの断面特性と軸方向の構成則。

軸方向は Abaqus 版（abaqus_inp.py）の *PLASTIC 表と同じ二直線：
  (0,0) → (εy, σy = yield_ratio·σu) → (εf, σu)   ε は公称ひずみ（伸び / 自然長）
ただし DER 版は**非線形弾性**として扱う（除荷で塑性ひずみは残らない）。
Cinch → Pull は単調載荷なので破断判定には影響しないが、除荷を含む解析では差が出る。
曲げは EI 一定の弾性に、自然曲率の更新による弾完全塑性（全塑性モーメント M_p = σy d³/6）を組み合わせる
（system.py の update_plastic）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..lines import Line


@dataclass(frozen=True)
class AxialLaw:
    youngs: float                 # E [MPa]
    area: float                   # A [mm^2]
    yield_stress: float | None = None   # σy [MPa]（None なら線形）
    ultimate: float | None = None       # σu [MPa]
    failure_strain: float | None = None  # εf

    @property
    def bilinear(self) -> bool:
        return self.yield_stress is not None

    @property
    def eps_y(self) -> float:
        return self.yield_stress / self.youngs

    @property
    def tangent2(self) -> float:
        """二直線目の接線係数 Et [MPa]。"""
        return (self.ultimate - self.yield_stress) / (self.failure_strain - self.eps_y)

    def stress(self, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """σ(ε) と dσ/dε。圧縮側は線形弾性。"""
        eps = np.asarray(eps, float)
        if not self.bilinear:
            return self.youngs * eps, np.full_like(eps, self.youngs)
        ey, sy, et = self.eps_y, self.yield_stress, self.tangent2
        hi = eps > ey
        sig = np.where(hi, sy + et * (eps - ey), self.youngs * eps)
        dsig = np.where(hi, et, self.youngs)
        return sig, dsig

    def energy_density(self, eps: np.ndarray) -> np.ndarray:
        """単位自然長あたりのひずみエネルギー Ψ(ε) = A ∫σ dε [N]。"""
        eps = np.asarray(eps, float)
        if not self.bilinear:
            return self.area * 0.5 * self.youngs * eps ** 2
        ey, sy, et = self.eps_y, self.yield_stress, self.tangent2
        de = eps - ey
        hi = 0.5 * self.youngs * ey ** 2 + sy * de + 0.5 * et * de ** 2
        return self.area * np.where(eps > ey, hi, 0.5 * self.youngs * eps ** 2)

    def force(self, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """軸力 N = Aσ と dN/dε。"""
        sig, dsig = self.stress(eps)
        return self.area * sig, self.area * dsig


@dataclass(frozen=True)
class Section:
    diameter: float
    axial: AxialLaw

    @property
    def inertia(self) -> float:
        return math.pi * self.diameter ** 4 / 64.0

    @property
    def bending_stiffness(self) -> float:
        """EI [N·mm^2]。"""
        return self.axial.youngs * self.inertia


def section_from_line(line: Line, elastic_only: bool = False) -> Section:
    """lines.py の仮値から断面を作る。σu は公称強力 ÷ 標準断面積（Line.tensile_strength_mpa）。"""
    m = line.material
    d = line.diameter
    area = math.pi * d ** 2 / 4.0
    if elastic_only:
        return Section(d, AxialLaw(m.youngs_mpa, area))
    su = line.tensile_strength_mpa
    sy = m.yield_ratio * su
    if m.failure_strain <= su / m.youngs_mpa:
        raise ValueError(
            f"{m.key} {line.gou:g}号: σu/E = {su / m.youngs_mpa:.3f} が破断伸度 {m.failure_strain} を超える。"
            "物性の組み合わせを見直すこと"
        )
    return Section(d, AxialLaw(m.youngs_mpa, area, sy, su, m.failure_strain))
