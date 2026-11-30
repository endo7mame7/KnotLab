"""仕掛け全体の強度の集計（合成データはテストの中だけで使う）。"""
from knotlab.rig import Element, combine, knot_element


def test_min_of_series_and_weakest():
    r = combine([Element("ライン", "line", 80.0, "straight"), Element("FG", "knot", 70.0, "break"),
                 Element("リーダー", "line", 70.5, "straight"), Element("クリンチ", "knot", 55.0, "break")])
    assert r.strength_n == 55.0 and r.weakest.name == "クリンチ" and not r.missing


def test_missing_element_leaves_strength_undetermined():
    r = combine([Element("ライン", "line", 80.0, "straight"), Element("FG", "knot", None),
                 Element("クリンチ", "knot", 55.0, "break")])
    assert r.strength_n is None and r.missing == ["FG"] and r.weakest.name == "クリンチ"


def test_knot_element_takes_slip_when_earlier():
    res = {"caseId": "x", "criteria": {"A": {"breakLoadN": None}}, "peakLoadN": 19.1, "slipped": True}
    e = knot_element("クリンチ", res)
    assert e.load_n == 19.1 and e.mode == "slip"
    res2 = {"caseId": "y", "criteria": {"A": {"breakLoadN": 24.4}}, "peakLoadN": 25.9, "slipped": True}
    assert knot_element("クリンチ", res2).mode == "break"
