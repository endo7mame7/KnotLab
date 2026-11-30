"""結び方の検査（位相不変量）の較正と、ノット形状の指紋。"""
import numpy as np
import pytest

from knotlab.knots import clinch, straight
from knotlab.lines import EYES, make_line
from knotlab.topology import _determinant_once, _rotation, eye_linking, knot_determinant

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
