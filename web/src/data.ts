// analysis/knotlab/export.py が書き出す JSON の型と読み込み

export type Vec3 = [number, number, number];

export interface CaseSummary {
  id: string;
  knot: string;
  material: string;
  gou: number;
  eye: string | null;
  model: "beam" | "solid";
  status: "geometry" | "result";
  efficiency: Record<string, number | null> | null;
}

export interface Index {
  schema: number;
  cases: CaseSummary[];
}

export interface Geometry {
  schema: number;
  caseId: string;
  knot: string;
  material: string;
  gou: number;
  diameterMm: number;
  lengthMm: number;
  points: Vec3[];
  standingEnd: number;
  tagEnd: number;
  eye: { key: string; ringRadiusMm: number; wireRadiusMm: number } | null;
  notes: Record<string, number>;
}

export type FieldKey = "utilA" | "utilB" | "axialStrain" | "curvature";

export interface ResultFrame {
  frame: number;
  loadN: number;
  pullMm: number;
  U: Vec3[];
  fields: Record<FieldKey, number[]>;
}

export interface CriterionResult {
  breakLoadN: number | null;
  efficiency: number | null;
  breakElement: number | null;
  breakFrame: number | null;
}

export interface Result {
  schema: number;
  caseId: string;
  straightStrengthN: number | null;
  criteria: Record<string, CriterionResult>;
  peakLoadN?: number;
  slipped?: boolean;
  slipEfficiency?: number | null;
  frames: ResultFrame[];
  meta: Record<string, string | number>;
}

const base = `${import.meta.env.BASE_URL}data`;

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`${base}/${path}`);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return (await res.json()) as T;
}

export const loadIndex = () => getJson<Index>("index.json");
export const loadGeometry = (id: string) => getJson<Geometry>(`cases/${id}/geometry.json`);
export const loadResult = (id: string) => getJson<Result>(`cases/${id}/result.json`);

/** 要素値（N-1 個）を節点値（N 個）へ：隣接要素の平均 */
export function elementToNode(values: number[], nodeCount: number): number[] {
  const out = new Array<number>(nodeCount);
  for (let i = 0; i < nodeCount; i++) {
    const a = values[Math.min(i, values.length - 1)];
    const b = values[Math.max(i - 1, 0)];
    out[i] = i === 0 ? a : i === nodeCount - 1 ? b : (a + b) / 2;
  }
  return out;
}

export const KNOT_LABELS: Record<string, string> = {
  clinch: "クリンチ",
  improved_clinch: "改良クリンチ",
  palomar: "パロマー",
  uni: "ユニノット",
  fg: "FGノット",
};

export const MATERIAL_LABELS: Record<string, string> = {
  nylon: "ナイロン",
  fluoro: "フロロ",
  pe: "PE",
};
