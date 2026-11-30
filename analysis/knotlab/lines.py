"""糸（ライン）と接続相手（アイ）の諸元。

単位系は mm / N / tonne / s（Abaqus 標準の mm 系）。
物性値はフェーズ1仕様書「材料モデル」節の仮値。感度解析で見直す前提。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

G = 9.80665  # m/s^2
KGF_PER_GOU = 1.814  # 号あたりの公称強力 [kgf]（ナイロン・フロロ。号数早見表より）

# 号数 → 標準直径 [mm]（ナイロン・フロロ）。
# 1・2・5号は号数早見表で確認済み。その他は標準直径表の値で要再確認。
STANDARD_DIAMETER_MM = {
    1.0: 0.165,
    1.5: 0.205,
    2.0: 0.235,
    2.5: 0.260,
    3.0: 0.285,
    4.0: 0.330,
    5.0: 0.370,
    6.0: 0.405,
    8.0: 0.470,
}


@dataclass(frozen=True)
class Material:
    key: str
    name_ja: str
    youngs_mpa: float          # 弾性率
    poisson: float
    density_t_mm3: float       # 密度 [tonne/mm^3]
    tensile_strength_mpa: float  # 引張強さ（公称強力を標準直径で割った値で上書きされる）
    failure_strain: float      # 破断伸度（真ひずみ扱い）
    friction: float            # 糸同士・糸とアイの摩擦係数（仮値）
    yield_ratio: float = 0.5   # 降伏応力 / 引張強さ（二直線近似の仮値）


MATERIALS = {
    # ナイロン：仕様書の仮値（E 2.5 GPa・伸度 28%）では σu/E が伸度を超えるため、
    # 範囲内（E 1.5〜3.5 GPa、伸度 20〜35%）で整合する組み合わせにしている
    "nylon": Material("nylon", "ナイロン", 3000.0, 0.35, 1.14e-9, 820.0, 0.32, 0.2),
    "fluoro": Material("fluoro", "フロロカーボン", 2700.0, 0.40, 1.78e-9, 820.0, 0.35, 0.2),
    # PE は編み構造を等価円断面で扱う（FG 用、参考値）
    "pe": Material("pe", "PE", 75000.0, 0.30, 0.97e-9, 3000.0, 0.04, 0.1),
}


@dataclass(frozen=True)
class Line:
    material: Material
    gou: float

    @property
    def diameter(self) -> float:
        if self.material.key == "pe":
            raise NotImplementedError("PE の等価直径はフェーズ1後半（FG）で定義する")
        return STANDARD_DIAMETER_MM[self.gou]

    @property
    def area(self) -> float:
        return math.pi * self.diameter ** 2 / 4.0

    @property
    def nominal_strength_n(self) -> float:
        """公称強力（表示強力）[N]。"""
        return self.gou * KGF_PER_GOU * G

    @property
    def tensile_strength_mpa(self) -> float:
        """公称強力 ÷ 標準断面積。材料表の値より号数ごとの実情に近い。"""
        return self.nominal_strength_n / self.area

    @property
    def slug(self) -> str:
        g = f"{self.gou:g}".replace(".", "p")
        return f"{self.material.key}_{g}go"


@dataclass(frozen=True)
class Eye:
    """接続相手のアイ（剛体リング）。wire_radius はアイ線材の半径。"""
    key: str
    ring_radius: float = 2.0     # リング中心線の半径 [mm]
    wire_radius: float = 0.5     # 線材半径 [mm]（線径 1.0 mm）


EYES = {
    "eye1": Eye("eye1", ring_radius=2.0, wire_radius=0.5),    # 線径 1.0 mm
    "eye06": Eye("eye06", ring_radius=1.5, wire_radius=0.3),  # 線径 0.6 mm
}


def make_line(material: str, gou: float) -> Line:
    return Line(MATERIALS[material], float(gou))
