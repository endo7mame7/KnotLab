"""Abaqus/Explicit 梁モデル（B31）の入力ファイル生成。

ステップ構成（仕様書「解析モデル」節）
  Step-1 Cinch : 本線端と端糸先端に締め込み力（直線強度の約10%）を与える
  Step-2 Pull  : 端糸を解放し、本線端を強制変位で引っ張る（破断判定は後処理）

単位系 mm / N / tonne / s。準静的とみなせるかは ALLKE/ALLIE（5%以下目安）で確認する。
初版のため、梁どうしの一般接触の書式は使用バージョンで要確認（コメント参照）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .knots import KnotGeometry
from .lines import Line

EYE_NODE0 = 100001
EYE_ELEM0 = 100001
EYE_REF = 200001


@dataclass
class StepSettings:
    cinch_ratio: float = 0.10      # 締め込み力 / 公称強力
    cinch_time: float = 2.0e-2     # [s]
    pull_time: float = 5.0e-2      # [s]
    pull_strain: float = 0.6       # 引張量 = pull_strain × 糸長（破断伸度を超えるまで）
    mass_scaling_dt: float = 2.0e-7
    field_intervals: int = 60


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def _pick_n1(points: np.ndarray) -> tuple[float, float, float]:
    """全要素の接線と最も平行になりにくい n1 方向を選ぶ（円形断面なので向き自体は結果に影響しない）。"""
    t = np.diff(points, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    cands = [np.array(v, float) / np.linalg.norm(v) for v in
             [(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1), (1, -1, 1), (1, 2, 3), (3, -2, 1)]]
    worst = [float(np.max(np.abs(t @ c))) for c in cands]
    best = cands[int(np.argmin(worst))]
    if min(worst) > 0.98:
        raise ValueError("n1 方向を決められない（接線がほぼ全方向を向いている）")
    return tuple(best)


def _material_block(line: Line) -> list[str]:
    m = line.material
    su = line.tensile_strength_mpa
    sy = m.yield_ratio * su
    ep_fail = m.failure_strain - su / m.youngs_mpa
    if ep_fail <= 0:
        raise ValueError(
            f"{m.key} {line.gou:g}号: 引張強さ {su:.0f} MPa / 弾性率 {m.youngs_mpa:.0f} MPa = "
            f"{su / m.youngs_mpa:.3f} が破断伸度 {m.failure_strain} を超える。物性の組み合わせを見直すこと"
        )
    return [
        f"*MATERIAL, NAME={m.key.upper()}",
        "*DENSITY",
        _fmt(m.density_t_mm3),
        "*ELASTIC",
        f"{_fmt(m.youngs_mpa)}, {_fmt(m.poisson)}",
        "** 二直線近似（仮）：降伏 = yield_ratio × 引張強さ、破断伸度で引張強さに到達",
        "*PLASTIC",
        f"{_fmt(sy)}, 0.",
        f"{_fmt(su)}, {_fmt(ep_fail)}",
    ]


def write_inp(geo: KnotGeometry, line: Line, case_id: str, steps: StepSettings | None = None) -> str:
    s = steps or StepSettings()
    p = geo.points
    n = len(p)
    r = geo.diameter / 2
    L = geo.length
    f_cinch = s.cinch_ratio * line.nominal_strength_n
    u_pull = s.pull_strain * L
    v_pull = u_pull / (0.95 * s.pull_time)  # VRAMP の面積 = 0.95 T
    tag = geo.tag_end % n
    out: list[str] = [
        "*HEADING",
        f"KnotLab {case_id} : {geo.knot} / {line.material.name_ja} {line.gou:g}go / d={geo.diameter} mm",
        "** units: mm, N, tonne, s",
        "*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO, CONTACT=NO",
        "**",
        "*NODE, NSET=LINE_N",
    ]
    out += [f"{i + 1}, {_fmt(x)}, {_fmt(y)}, {_fmt(z)}" for i, (x, y, z) in enumerate(p)]
    out.append("*ELEMENT, TYPE=B31, ELSET=LINE")
    out += [f"{i + 1}, {i + 1}, {i + 2}" for i in range(n - 1)]
    out += [
        f"*NSET, NSET=PULL_END\n{geo.standing_end % n + 1}",
        f"*NSET, NSET=TAG_END\n{tag + 1}",
        f"*BEAM SECTION, ELSET=LINE, MATERIAL={line.material.key.upper()}, SECTION=CIRC",
        _fmt(r),
        ", ".join(_fmt(v) for v in _pick_n1(p)),
    ]
    out += _material_block(line)

    if geo.eye is not None:
        e = geo.eye
        ne = 64
        th = np.linspace(0, 2 * math.pi, ne, endpoint=False)
        ring = np.column_stack([np.zeros(ne), e.ring_radius * np.cos(th), e.ring_radius * np.sin(th)])
        out.append("*NODE, NSET=EYE_N")
        out += [f"{EYE_NODE0 + k}, {_fmt(x)}, {_fmt(y)}, {_fmt(z)}" for k, (x, y, z) in enumerate(ring)]
        out.append(f"{EYE_REF}, 0., 0., 0.")
        out.append(f"*NSET, NSET=EYE_REF\n{EYE_REF}")
        out.append("*ELEMENT, TYPE=B31, ELSET=EYE")
        out += [f"{EYE_ELEM0 + k}, {EYE_NODE0 + k}, {EYE_NODE0 + (k + 1) % ne}" for k in range(ne)]
        out += [
            "*BEAM SECTION, ELSET=EYE, MATERIAL=STEEL, SECTION=CIRC",
            _fmt(e.wire_radius),
            "1., 0., 0.",
            "*MATERIAL, NAME=STEEL",
            "*DENSITY\n7.85e-09",
            "*ELASTIC\n206000., 0.3",
            f"*RIGID BODY, REF NODE={EYE_REF}, ELSET=EYE",
        ]
        fixed = "EYE_REF"
    else:
        out.append(f"*NSET, NSET=FIX_END\n{tag + 1}")
        fixed = "FIX_END"

    out += [
        "** 振幅は各ステップのステップ時間で定義（TIME=STEP TIME が既定）",
        "*AMPLITUDE, NAME=CINCH, DEFINITION=SMOOTH STEP",
        f"0., 0., {_fmt(0.8 * s.cinch_time)}, 1.",
        "*AMPLITUDE, NAME=VRAMP",
        f"0., 0., {_fmt(0.1 * s.pull_time)}, 1., {_fmt(s.pull_time)}, 1.",
        "*SURFACE INTERACTION, NAME=FRIC",
        "*FRICTION",
        _fmt(line.material.friction),
        "**",
        "*BOUNDARY",
        f"{fixed}, ENCASTRE",
        "PULL_END, 2, 3",
        "**",
        "** ---------------- Step-1 Cinch ----------------",
        "*STEP, NAME=Cinch, NLGEOM=YES",
        "*DYNAMIC, EXPLICIT",
        f", {_fmt(s.cinch_time)}",
        "*BULK VISCOSITY",
        "0.06, 1.2",
        f"*FIXED MASS SCALING, TYPE=BELOW MIN, DT={_fmt(s.mass_scaling_dt)}",
        "** 一般接触（梁の断面半径を考慮）。梁どうしの接触の扱いはバージョン依存のため要確認",
        "*CONTACT",
        "*CONTACT INCLUSIONS, ALL EXTERIOR",
        "*CONTACT PROPERTY ASSIGNMENT",
        ", , FRIC",
        "*CLOAD, AMPLITUDE=CINCH",
        f"PULL_END, 1, {_fmt(f_cinch)}",
    ]
    if geo.tag_pull_dir is not None:
        for k, comp in enumerate(geo.tag_pull_dir):
            if abs(comp) > 0:
                out.append(f"TAG_END, {k + 1}, {_fmt(f_cinch * comp)}")
    out += _outputs(s, s.cinch_time)
    out += [
        "*END STEP",
        "**",
        "** ---------------- Step-2 Pull ----------------",
        "*STEP, NAME=Pull, NLGEOM=YES",
        "*DYNAMIC, EXPLICIT",
        f", {_fmt(s.pull_time)}",
        "*CLOAD, OP=NEW",
        "** 締め込み後の位置から引くため速度で与える（変位指定だと原点へ戻ってしまう）",
        "*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=VRAMP",
        f"PULL_END, 1, 1, {_fmt(v_pull)}",
    ]
    out += _outputs(s, s.pull_time)
    out += ["*END STEP", ""]
    return "\n".join(out)


def _outputs(s: StepSettings, step_time: float) -> list[str]:
    return [
        f"*OUTPUT, FIELD, NUMBER INTERVAL={s.field_intervals}",
        "*NODE OUTPUT",
        "U, RF",
        "*ELEMENT OUTPUT, ELSET=LINE",
        "SF, SE",
        f"*OUTPUT, HISTORY, TIME INTERVAL={_fmt(step_time / 500)}",
        "*NODE OUTPUT, NSET=PULL_END",
        "U1, RF1",
        "*ENERGY OUTPUT",
        "ALLKE, ALLIE, ALLFD",
    ]
