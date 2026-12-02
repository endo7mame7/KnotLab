"""結び方の検査（位相不変量）の較正と、ノット形状の指紋。"""
import numpy as np
import pytest

from knotlab.knots import KNOTS, clinch, straight
from knotlab.lines import EYES, make_line
from knotlab.topology import _determinant_once, _rotation, eye_linking, knot_determinant, tag_knot_determinant

T = np.linspace(0, 2 * np.pi, 400, endpoint=False)
KNOWN = {
    "unknot": (np.column_stack([np.cos(T), np.sin(T), 0 * T]), 1),
    "trefoil": (np.column_stack([np.sin(T) + 2 * np.sin(2 * T), np.cos(T) - 2 * np.cos(2 * T), -np.sin(3 * T)]), 3),
    "figure8": (np.column_stack([(2 + np.cos(2 * T)) * np.cos(3 * T), (2 + np.cos(2 * T)) * np.sin(3 * T),
                                 np.sin(4 * T)]), 5),
}


@pytest.mark.parametrize("name", sorted(KNOWN))
def test_determinant_of_known_closed_knots(name):
    curve, det = KNOWN[name]
    rng = np.random.default_rng(1)
    assert {_determinant_once(curve @ _rotation(rng).T) for _ in range(5)} == {det}


def test_straight_line_is_unknotted():
    assert knot_determinant(straight(make_line("nylon", 2)).points) == 1


@pytest.mark.parametrize("turns", [1, 2, 3, 5])
def test_clinch_fingerprint(turns):
    """クリンチ n 回巻き（アイを抜いた糸）は行列式 4n+3 の系列。アイの円板を1回くぐる。"""
    geo = clinch(make_line("nylon", 2), EYES["eye1"], turns=turns)
    rng = np.random.default_rng(0)
    from knotlab.topology import close_curve
    P = close_curve(geo.points)
    assert {_determinant_once(P @ _rotation(rng).T) for _ in range(5)} == {4 * turns + 3}
    link, passes = eye_linking(geo.points, geo.eye.ring_radius)
    assert abs(link) == 1 and passes == 1


@pytest.mark.parametrize("turns", [1, 2, 5])
def test_improved_clinch_fingerprint(turns):
    """改良クリンチ：クリンチ（4n+3）にもう一度くぐらせるので系列が変わる（4n+7）。アイは1回くぐる。"""
    geo = KNOTS["improved_clinch"](make_line("nylon", 2), EYES["eye1"], turns=turns)
    assert knot_determinant(geo.points) == 4 * turns + 7
    link, passes = eye_linking(geo.points, geo.eye.ring_radius)
    assert abs(link) == 1 and passes == 1


@pytest.mark.parametrize("turns", [1, 2, 3, 5])
def test_uni_fingerprint(turns):
    """ユニ：端糸だけで turns 回の多重ひと結び＝トーラス結び目 T(2, 2n+1)（行列式 2n+1）。
    1回＝ひと結び（3）、2回＝二重のひと結び（5_1、5）。全体ではヌースなので糸だけの行列式は 1。"""
    geo = KNOTS["uni"](make_line("nylon", 2), EYES["eye1"], turns=turns)
    assert tag_knot_determinant(geo.points, geo.notes["tagStart"]) == 2 * turns + 1
    assert knot_determinant(geo.points) == 1
    link, passes = eye_linking(geo.points, geo.eye.ring_radius)
    assert abs(link) == 1 and passes == 1


@pytest.mark.parametrize("knot", ["clinch", "improved_clinch", "palomar", "uni"])
@pytest.mark.parametrize("gou", [2.0, 4.0, 8.0])
@pytest.mark.parametrize("eye", sorted(EYES))
def test_knot_shapes_are_clear(knot, gou, eye):
    """食い込みなし・最小曲率半径 ≥ 0.9d（全ノット・全号数・全アイ）。"""
    from knotlab.knots import check_clearance
    chk = check_clearance(KNOTS[knot](make_line("fluoro", gou), EYES[eye]))
    assert chk["clear"], chk


@pytest.mark.parametrize("gou", [2.0, 8.0])
def test_palomar_fingerprint(gou):
    """パロマー：本線側の1本をループ B の先端まで取り出すと、二つ折りで作ったひと結び（行列式 3）。
    アイの円板は 3 回くぐる（2本並び＋ループ B の内側の脚）。"""
    import numpy as np
    geo = KNOTS["palomar"](make_line("nylon", gou), EYES["eye1"])
    p, tip = geo.points, geo.notes["loopTip"]
    half = np.vstack([p[: tip + 1], np.linspace(p[tip], p[tip] + np.array([-30.0, 0, 0]), 60)[1:]])
    assert knot_determinant(half) == 3
    link, passes = eye_linking(p, geo.eye.ring_radius)
    assert abs(link) == 1 and passes == 3


def test_eye_linking_ignores_tag_pointing_at_ring():
    """アイから外れた糸の端がリングの方を向いていても、掛かっているとは数えない。"""
    t = np.linspace(0, 1, 50)
    p = np.stack([30 - 25 * t, 0.5 + 0 * t, 0 * t], axis=1)   # x=30 → 5、端は -x 向き（円板の方）
    assert eye_linking(p, 2.0) == (0, 0)
