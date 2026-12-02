import { COLORBAR_CSS } from "./colormap";
import {
  KNOT_LABELS,
  MATERIAL_LABELS,
  elementToNode,
  loadGeometry,
  loadIndex,
  loadResult,
  type CaseSummary,
  type FieldKey,
  type Geometry,
  type Result,
  type Vec3,
} from "./data";
import { KnotScene } from "./scene";

const KNOT_ORDER = ["clinch", "improved_clinch", "palomar", "uni", "fg"];
const FIELDS: { key: FieldKey; label: string; criterion?: string }[] = [
  { key: "utilA", label: "判定A：表面ひずみ / 破断伸度", criterion: "A" },
  { key: "utilB", label: "判定B：張力＋曲げ", criterion: "B" },
];

interface State {
  knot: string;
  material: string;
  gou: number;
  eye: string;
  field: FieldKey;
  frame: number;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function optionButton(label: string, pressed: boolean, onClick: () => void, disabled = false): HTMLButtonElement {
  const b = document.createElement("button");
  b.className = "opt";
  b.type = "button";
  b.textContent = label;
  b.setAttribute("aria-pressed", String(pressed));
  b.disabled = disabled;
  b.addEventListener("click", onClick);
  return b;
}

async function main(): Promise<void> {
  $("colorbar").style.background = COLORBAR_CSS;
  const scene = new KnotScene($("canvas"));
  const index = await loadIndex();
  const cases = index.cases;
  const first = cases[0];
  if (!first) {
    $("case-title").textContent = "データがありません";
    return;
  }
  const state: State = {
    knot: first.knot, material: first.material, gou: first.gou, eye: first.eye ?? "",
    field: "utilA", frame: 0,
  };
  let geo: Geometry | null = null;
  let result: Result | null = null;
  let loadedId = "";

  const current = (): CaseSummary | undefined =>
    cases.find((c) => c.knot === state.knot && c.material === state.material && c.gou === state.gou &&
      (c.eye ?? "") === state.eye);

  const uniq = <T>(xs: T[]) => [...new Set(xs)];

  function renderControls(): void {
    const knots = $("knots");
    knots.replaceChildren(
      ...KNOT_ORDER.map((k) => {
        const has = cases.some((c) => c.knot === k);
        const label = (KNOT_LABELS[k] ?? k) + (has ? "" : "（準備中）");
        return optionButton(label, state.knot === k, () => select({ knot: k }), !has);
      }),
    );
    const ofKnot = cases.filter((c) => c.knot === state.knot);
    $("materials").replaceChildren(
      ...uniq(ofKnot.map((c) => c.material)).map((m) =>
        optionButton(MATERIAL_LABELS[m] ?? m, state.material === m, () => select({ material: m })),
      ),
    );
    const ofMat = ofKnot.filter((c) => c.material === state.material);
    $("gous").replaceChildren(
      ...uniq(ofMat.map((c) => c.gou)).sort((a, b) => a - b).map((g) =>
        optionButton(`${g}号`, state.gou === g, () => select({ gou: g })),
      ),
    );
    $("eyes").replaceChildren(
      ...uniq(ofMat.filter((c) => c.gou === state.gou).map((c) => c.eye ?? "")).map((e) =>
        optionButton(e === "eye1" ? "アイ 線径1.0mm" : e === "eye06" ? "アイ 線径0.6mm" : e || "なし",
          state.eye === e, () => select({ eye: e })),
      ),
    );
    $("fields").replaceChildren(
      ...FIELDS.map((f) =>
        optionButton(f.label.split("：")[0], state.field === f.key, () => select({ field: f.key }), !result),
      ),
    );
  }

  /** 選択を変え、組み合わせが無ければ同じノットの最初のケースに寄せる（判定の切り替えではフレームを保つ） */
  function select(patch: Partial<State>): void {
    Object.assign(state, patch, "frame" in patch || "field" in patch ? {} : { frame: 0 });
    if (!current()) {
      const fallback =
        cases.find((c) => c.knot === state.knot && c.material === state.material && c.gou === state.gou) ??
        cases.find((c) => c.knot === state.knot && c.material === state.material) ??
        cases.find((c) => c.knot === state.knot);
      if (fallback) Object.assign(state, { material: fallback.material, gou: fallback.gou, eye: fallback.eye ?? "" });
    }
    void update();
  }

  async function update(): Promise<void> {
    const c = current();
    if (!c) return;
    if (c.id !== loadedId) {
      loadedId = c.id;
      geo = await loadGeometry(c.id);
      result = c.status === "result" ? await loadResult(c.id) : null;
      scene.setGeometry(geo);
      const slider = $<HTMLInputElement>("frame");
      slider.max = String(result ? result.frames.length - 1 : 0);
      slider.disabled = !result;
    }
    renderControls();
    renderCase(c);
  }

  function renderCase(c: CaseSummary): void {
    if (!geo) return;
    $("case-title").textContent = KNOT_LABELS[c.knot] ?? c.knot;
    $("case-sub").textContent =
      `${MATERIAL_LABELS[c.material] ?? c.material} ${c.gou}号 · φ${geo.diameterMm} mm` +
      (geo.notes.turns ? ` · ${geo.notes.turns}回巻き` : "");
    $("badge").hidden = !!result;

    const field = FIELDS.find((f) => f.key === state.field)!;
    $("field-label").textContent = result ? field.label : "—";

    const facts: [string, string][] = [
      ["線径", `${geo.diameterMm} mm`],
      ["糸長（モデル）", `${geo.lengthMm.toFixed(1)} mm`],
      ["節点数", `${geo.points.length}`],
    ];
    if (geo.eye) facts.push(["アイ", `リング半径 ${geo.eye.ringRadiusMm} mm / 線径 ${geo.eye.wireRadiusMm * 2} mm`]);

    if (!result) {
      scene.setShape(geo.points, null);
      scene.setMarker(null);
      $("eff").textContent = "—";
      $("eff-note").textContent = "DER で解析すると表示されます（python -m knotlab solve）";
      $("frame-label").textContent = "—";
    } else {
      const fr = result.frames[state.frame];
      const shape: Vec3[] = geo.points.map((p, i) => {
        const u = fr.U[i] ?? [0, 0, 0];
        return [p[0] + u[0], p[1] + u[1], p[2] + u[2]];
      });
      scene.setShape(shape, elementToNode(fr.fields[state.field], geo.points.length));
      const crit = result.criteria[field.criterion ?? "A"];
      const eff = crit?.efficiency;
      $("eff").textContent = eff == null ? "—" : (eff * 100).toFixed(1);
      $("eff-note").textContent =
        crit?.breakLoadN != null
          ? `破断荷重 ${crit.breakLoadN.toFixed(2)} N`
          : result.slipped && result.slipEfficiency != null
            ? `この基準で破断する前にすべって抜けた（最大荷重 ${result.peakLoadN?.toFixed(2)} N、直線強度比 ${(result.slipEfficiency * 100).toFixed(1)}%）`
            : "この基準では破断に達していません";
      const be = crit?.breakElement;
      const reached = crit?.breakFrame != null && fr.frame >= Math.floor(crit.breakFrame);
      scene.setMarker(be != null && reached ? shape[Math.min(be + 1, shape.length - 1)] : null);
      $("frame-label").textContent = `${fr.loadN.toFixed(2)} N`;
      if (result.straightStrengthN) facts.push(["直線強度（解析）", `${result.straightStrengthN.toFixed(2)} N`]);
      // 最大荷重は判定で破断したあとも上がる（要素を消さない）ので、強度としてはすべり抜けのときだけ出す
      if (result.slipped) {
        const se = result.slipEfficiency;
        const brokeFirst = crit?.breakLoadN != null && result.peakLoadN != null && crit.breakLoadN < result.peakLoadN;
        facts.push([
          "すべり",
          brokeFirst
            ? "この基準では破断が先（そのあと抜けた）"
            : `抜けた（最大荷重 ${result.peakLoadN?.toFixed(2)} N${se == null ? "" : `、直線強度比 ${(se * 100).toFixed(1)}%`}）`,
        ]);
      }
    }
    $("facts").replaceChildren(
      ...facts.flatMap(([k, v]) => {
        const dt = document.createElement("dt");
        dt.textContent = k;
        const dd = document.createElement("dd");
        dd.textContent = v;
        return [dt, dd];
      }),
    );
  }

  $<HTMLInputElement>("frame").addEventListener("input", (e) => {
    select({ frame: Number((e.target as HTMLInputElement).value) });
  });

  await update();
}

main().catch((err) => {
  console.error(err);
  $("case-title").textContent = "読み込みに失敗しました";
});
