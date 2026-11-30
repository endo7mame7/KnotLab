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


def _clinch_ctrl(line: Line, eye: Eye, turns: int) -> tuple[list, dict]:
    """クリンチ系の制御点（小ループを +z 向きにくぐるところまで）と寸法。"""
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
    dims = dict(d=d, R=R, rho=rho, y_s=y_s, y_t=y_t, a=a, pitch=pitch, r_ret=r_ret, x_d=x_d, x1=x1)
    return ctrl, dims


def clinch(line: Line, eye: Eye, turns: int = 5) -> KnotGeometry:
    """クリンチノット（緩めた初期形状）。

    1. 本線：y = y_s を -x へ進み、リングの穴を通る
    2. アイ線材に半円で巻き付いて折り返し、y = y_t を +x へ
    3. 本線の周りに turns 回巻き付く（最初の半周で半径を縮める）
    4. 外側を通って戻り、アイ近くの小さなループ（z=0 面）を下から上へくぐる
    """
    ctrl, k = _clinch_ctrl(line, eye, turns)
    ctrl.append((k["x_d"], k["R"], k["r_ret"] + 6.0 * k["d"]))
    pts = _finish(ctrl, line)
    return KnotGeometry(
        "clinch", pts, k["d"], eye, standing_end=0, tag_end=len(pts) - 1,
        tag_pull_dir=(1.0, 0.0, 0.0),  # 端糸は本線と同じ向き（+x）に引いて締める
        notes={"turns": turns, "wrapRadius": k["a"], "pitch": k["pitch"]},
    )


def improved_clinch(line: Line, eye: Eye, turns: int = 5) -> KnotGeometry:
    """改良クリンチノット（緩めた初期形状）。

    クリンチと同じく小ループを +z 向きにくぐったあと、端糸を折り返して、
    「戻り経路（-z 側）と本線の間にできた大きなループ」に上（+y）から下（-y）へ通す。
    大ループを通る位置は巻き付きの手前（x_d < x < x1）で、コイルとは干渉しない。
    """
    ctrl, k = _clinch_ctrl(line, eye, turns)
    d, y_s, y_t, r_ret = k["d"], k["y_s"], k["y_t"], k["r_ret"]
    x_m = 0.5 * (k["x_d"] + k["x1"])      # 大ループをくぐる x 位置
    z_m = -0.5 * r_ret                    # 本線（z=0）と戻り経路（z=-r_ret）の中間
    y_over = y_t + 1.8 * d                # 端糸の立ち上がり（y_t）の上を越える高さ
    ctrl.append((x_m, y_over, 0.6 * r_ret))
    ctrl.append((x_m, y_over, z_m))
    ctrl.append((x_m, y_s, z_m))                    # 大ループの面（y = y_s）を上から下へ
    ctrl.append((x_m + 1.0 * d, y_s - 2.5 * d, z_m))
    ctrl.append((x_m + 3.0 * d, y_s - 3.5 * d, z_m))
    ctrl.append((x_m + 9.0 * d, y_s - 3.5 * d, z_m))  # 端糸は +x へ
    pts = _finish(ctrl, line)
    return KnotGeometry(
        "improved_clinch", pts, d, eye, standing_end=0, tag_end=len(pts) - 1,
        tag_pull_dir=(1.0, 0.0, 0.0),
        notes={"turns": turns, "wrapRadius": k["a"], "pitch": k["pitch"]},
    )


def uni(line: Line, eye: Eye, turns: int = 5) -> KnotGeometry:
    """ユニノット（アイ側。緩めた初期形状）。

    1. 本線：y = y_s を -x へ進み、リングの穴を通ってアイ線材に巻き付き、折り返す
    2. 端糸を本線の上（y = y_s + s）に沿わせて +x へ（2本並び＝ダブルライン）
    3. 先で +z 側へ巻き上げ、z = h の高さを -x へ戻って輪（サークル）を作る
    4. 輪の上辺からダブルラインの手前（+y）を横切って下へ降り、輪の中を通りながら
       ダブルラインの周りに turns 回巻き付く（アイ側 → 先へ。裏 → 輪の中 → 表 → 下の順）
    5. 巻き終わりは -y 側。端糸は本線の下を +x へ出る
    端糸だけを見ると turns 回の多重ひと結び（トーラス結び目 T(2, 2·turns+1)、行列式 2·turns+1）。
    本線やアイと合わせると、コイルを折り返しやリングの上から抜き取れるので位相的には外せる（保持は力学的）。
    """
    d = line.diameter
    R, rw = eye.ring_radius, eye.wire_radius
    gap = 1.0 * d
    rho = rw + d / 2 + gap
    y_s, y_t = R - rho, R + rho
    sep = 1.3 * d                         # ダブルラインの中心間隔
    y_r = y_s + sep                       # 端糸の戻り（ダブルラインの上側）
    y_a = y_s + sep / 2                   # ダブルラインの軸
    a = sep / 2 + 1.4 * d                 # 巻き付き半径（ダブルラインの軸まわり）
    pitch = 2.2 * d
    h = a + 1.6 * d                       # 輪の上辺の高さ（z）
    x_c = rw + 4.0 * d                    # 端糸がダブルラインの高さに降りきる x
    x_a = x_c + 3.0 * d                   # 巻き付き開始
    total = 2 * math.pi * turns + 0.5 * math.pi
    x_b = x_a + pitch * total / (2 * math.pi)
    x_curl = x_b + 3.0 * d                # 巻き上げる位置
    x_far = x_curl + 20.0 * d

    ctrl: list[tuple[float, float, float]] = []
    for x in np.linspace(x_far, 0.0, 8):
        ctrl.append((x, y_s, 0.0))
    for phi in np.linspace(0.0, math.pi, 9)[1:]:
        ctrl.append((-rho * math.sin(phi), R - rho * math.cos(phi), 0.0))
    ctrl.append((0.5 * x_c, 0.5 * (y_t + y_r), 0.0))
    for x in np.linspace(x_c, x_curl, 6):
        ctrl.append((x, y_r, 0.0))
    # 巻き上げ（xz 面の半円、+x 側へ膨らむ）
    rc = h / 2
    for phi in np.linspace(0.0, math.pi, 7)[1:]:
        ctrl.append((x_curl + rc * math.sin(phi), y_r + (y_a - y_r) * phi / math.pi, rc - rc * math.cos(phi)))
    for x in np.linspace(x_curl, x_a - 1.5 * d, 5):
        ctrl.append((x, y_a, h))
    # 輪の上辺から、ダブルラインの手前（+y 側）を横切って下（-z 側）へ降り、巻き付きを始める。
    # 巻きは 裏（-y）→ 輪の中（+z）→ 表（+y）→ 下（-z）の向き（角度を減らす向き）
    ctrl.append((x_a - 1.6 * d, y_a + 0.5 * a, 0.8 * h))
    ctrl.append((x_a - 0.9 * d, y_a + (a + 0.3 * d), 0.0))
    for t in np.linspace(-0.5 * math.pi, -0.5 * math.pi - total, int(total / (math.pi / 8)) + 1):
        x = x_a + pitch * abs(t + 0.5 * math.pi) / (2 * math.pi)
        ctrl.append((x, y_a + a * math.cos(t), a * math.sin(t)))
    # 巻き終わり（-y 側）から下へ出て、本線の下を +x へ
    y_low = y_a - a - 1.4 * d
    ctrl.append((x_b + 1.2 * d, y_low, 0.0))
    for x in np.linspace(x_b + 3.0 * d, x_b + 12.0 * d, 3):
        ctrl.append((x, y_low, 0.0))
    pts = _finish(ctrl, line)
    imin = int(np.argmin(pts[:, 0]))
    tag_start = imin + int(np.argmax(pts[imin:, 0] > 0.5 * x_c))   # アイを回って端糸が戻り始める点
    return KnotGeometry(
        "uni", pts, d, eye, standing_end=0, tag_end=len(pts) - 1,
        tag_pull_dir=(1.0, 0.0, 0.0),
        notes={"turns": turns, "wrapRadius": a, "pitch": pitch, "tagStart": tag_start},
    )


KNOTS = {"clinch": clinch, "improved_clinch": improved_clinch, "uni": uni}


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
