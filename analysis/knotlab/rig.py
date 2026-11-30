"""仕掛け全体の強度（ユーザー要望：釣りの仕掛けとしての全体強度を見たい）。

仕掛けは直列のつながりなので、全体の強度は各要素の破断荷重の最小値で決まる：

    メインライン（直線） ─ ライン×リーダーの結び（FG など） ─ リーダー（直線） ─ リーダー×スナップの結び（クリンチ等）
    リーダーなし：メインライン（直線） ─ メインライン×スナップの結び

各要素の破断荷重は解析結果（result.json の breakLoadN、またはすべり抜けの最大荷重 peakLoadN）から取る。
**解析していない要素は推定値を入れず「未解析」とし、全体強度も確定させない**（CLAUDE.md の規約）。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Element:
    name: str                     # 例：「メインライン PE 1号（直線）」「FG」「リーダー フロロ 4号（直線）」「クリンチ」
    kind: str                     # "line" | "knot"
    load_n: float | None          # 破断荷重 [N]（未解析なら None）
    mode: str | None = None       # "break"（判定で破断）/ "slip"（すべり抜け）/ "straight"
    case_id: str | None = None


@dataclass
class RigStrength:
    elements: list[Element]
    strength_n: float | None      # 全体の強度（未解析の要素があれば None）
    weakest: Element | None       # 解析済みの要素のうち最も弱いもの
    missing: list[str] = field(default_factory=list)


def knot_element(name: str, result: dict, criterion: str = "A") -> Element:
    """result.json からノット要素を作る。判定での破断荷重と、すべり抜けの最大荷重の小さい方。"""
    br = (result.get("criteria") or {}).get(criterion, {}).get("breakLoadN")
    slip = result.get("peakLoadN") if result.get("slipped") else None
    cands = [(v, m) for v, m in ((br, "break"), (slip, "slip")) if v is not None]
    if not cands:
        return Element(name, "knot", None, None, result.get("caseId"))
    v, m = min(cands)
    return Element(name, "knot", float(v), m, result.get("caseId"))


def combine(elements: list[Element]) -> RigStrength:
    known = [e for e in elements if e.load_n is not None]
    missing = [e.name for e in elements if e.load_n is None]
    weakest = min(known, key=lambda e: e.load_n) if known else None
    strength = None if missing or weakest is None else weakest.load_n
    return RigStrength(elements, strength, weakest, missing)
