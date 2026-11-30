"""ノットの初期（緩めた）中心線形状。

座標系：引張方向 = +x。アイは x=0 面の剛体リング（中心 = 原点、半径 R）。
糸はリング上端 (0, R, 0) の線材に巻き付いて折り返す。
中心線は「本線の端（引張側）→ アイ → 端糸の先端」の順に並べる。

ここで作るのは締め込み前の緩い形状。締め込みは解析の1ステップ目で行う。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .curve import catmull_rom, curvature, fair_curvature, min_distance_to_ring, min_self_distance, resample
from .lines import Eye, Line


@dataclass
class KnotGeometry:
    knot: str
    points: np.ndarray            # 中心線 [N,3] mm（要素長でサンプリング済み）
    diameter: float
    eye: Eye | None
    standing_end: int = 0         # 引張端のインデックス
    tag_end: int = -1             # 端糸先端のインデックス（ストレートは None）
    tag_pull_dir: tuple[float, float, float] | None = None
    notes: dict = field(default_factory=dict)

    @property
    def length(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))


def element_length(line: Line) -> float:
    return 0.25 * line.diameter


MIN_BEND_RADIUS = 1.1  # 初期形状の最小曲率半径 / 線径（制御点補間の折れを除く）


def _finish(ctrl, line: Line) -> np.ndarray:
    """制御点 → Catmull-Rom → 要素長で再サンプリング → 折れのフェアリング → 再サンプリング。"""
    dense = catmull_rom(np.array(ctrl), samples_per_seg=16)
    pts = resample(dense, element_length(line))
    pts = fair_curvature(pts, MIN_BEND_RADIUS * line.diameter)
    return resample(pts, element_length(line))


def straight(line: Line, length_d: float = 60.0) -> KnotGeometry:
    """直線引張（結節強度の分母を求める基準モデル）。"""
    d = line.diameter
    pts = np.array([[length_d * d, 0.0, 0.0], [0.0, 0.0, 0.0]])
    pts = resample(pts, element_length(line))
    return KnotGeometry("straight", pts, d, None, standing_end=0, tag_end=len(pts) - 1)


def clinch(line: Line, eye: Eye, turns: int = 5) -> KnotGeometry:
    """クリンチノット（緩めた初期形状）。

    1. 本線：y = y_s を -x へ進み、リングの穴を通る
    2. アイ線材に半円で巻き付いて折り返し、y = y_t を +x へ
    3. 本線の周りに turns 回巻き付く（最初の半周で半径を縮める）
    4. 外側を通って戻り、アイ近くの小さなループ（z=0 面）を下から上へくぐる
    """
    d = line.diameter
    R, rw = eye.ring_radius, eye.wire_radius
    gap = 1.0 * d                       # 締め込み前のすき間
    rho = rw + d / 2 + gap              # アイ線材まわりの折り返し半径
    y_s, y_t = R - rho, R + rho         # 本線・端糸の高さ
    a = 1.6 * d                         # 巻き付き半径（本線の軸まわり）
    pitch = 2.2 * d
    r_ret = a + 1.6 * d                 # 戻りの通り道の半径
    x_d = rw + 2.0 * d                  # 小ループをくぐる x 位置
    x1 = 2.0 * x_d                      # 巻き付き開始

    total = 2 * math.pi * turns + 1.5 * math.pi  # 最後に -z 側（角度 -π/2）で終える
    x_end = x1 + pitch * total / (2 * math.pi)
    x_far = x_end + 20.0 * d

    ctrl: list[tuple[float, float, float]] = []
    # 1. 本線
    for x in np.linspace(x_far, 0.0, 6):
        ctrl.append((x, y_s, 0.0))
    # 2. アイ線材まわりの半円（-x 側）
    for phi in np.linspace(0.0, math.pi, 9)[1:]:
        ctrl.append((-rho * math.sin(phi), R - rho * math.cos(phi), 0.0))
    ctrl.append((x1 * 0.5, y_t, 0.0))
    # 3. 巻き付き（本線軸 (y_s, 0) まわり。角度0 = +y 方向から開始）
    for t in np.linspace(0.0, total, int(total / (math.pi / 8)) + 1):
        r = a + (2 * rho - a) * max(0.0, 1.0 - t / math.pi)
        x = x1 + pitch * t / (2 * math.pi)
        ctrl.append((x, y_s + r * math.cos(t), r * math.sin(t)))
    # 4. 外へ出て -z 側を戻り、小ループをくぐる
    ctrl.append((x_end + 1.0 * d, y_s, -r_ret))
    for x in np.linspace(x_end, x_d + 1.5 * d, 4):
        ctrl.append((x, y_s, -r_ret))
    ctrl.append((x_d, R, -r_ret))
    ctrl.append((x_d, R, 0.0))
    ctrl.append((x_d, R, r_ret))
    ctrl.append((x_d, R, r_ret + 6.0 * d))

    pts = _finish(ctrl, line)
    geo = KnotGeometry(
        "clinch", pts, d, eye, standing_end=0, tag_end=len(pts) - 1,
        tag_pull_dir=(1.0, 0.0, 0.0),  # 端糸は本線と同じ向き（+x）に引いて締める
        notes={"turns": turns, "wrapRadius": a, "pitch": pitch},
    )
    return geo


KNOTS = {"clinch": clinch}


def check_clearance(geo: KnotGeometry) -> dict:
    """初期形状のチェック（食い込み・最小曲率半径）。clear が False の形状は解析に回さない。"""
    d = geo.diameter
    dmin, i, j = min_self_distance(geo.points, exclude_arc=2.0 * d)
    out = {"selfMin": dmin, "selfPair": (i, j), "selfOk": dmin >= 1.02 * d}
    if geo.eye is not None:
        ring = min_distance_to_ring(geo.points, geo.eye.ring_radius)
        out.update(ringMin=ring, ringOk=ring >= 1.02 * (geo.eye.wire_radius + d / 2))
    kmax = float(np.max(curvature(geo.points)))
    out["minBendRadius"] = 1.0 / kmax if kmax > 0 else math.inf
    # 再サンプリングで少し下がるので、フェアリングの目標（1.1d）より緩い 0.9d で判定する
    out["bendOk"] = out["minBendRadius"] >= 0.9 * d
    out["clear"] = out["selfOk"] and out.get("ringOk", True) and out["bendOk"]
    return out
