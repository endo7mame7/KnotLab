// 応力カラーマップ（青→緑→黄→赤）。コンセプト画面と同じ配色。

const STOPS: [number, [number, number, number]][] = [
  [0.0, [0x3b, 0x6f, 0xd8]],
  [0.45, [0x3f, 0xc1, 0xa5]],
  [0.75, [0xf2, 0xc1, 0x4e]],
  [1.0, [0xef, 0x5b, 0x3a]],
];

/** t ∈ [0,1] → RGB（0〜1） */
export function colormap(t: number): [number, number, number] {
  const x = Math.min(Math.max(Number.isFinite(t) ? t : 0, 0), 1);
  for (let i = 1; i < STOPS.length; i++) {
    const [t1, c1] = STOPS[i];
    const [t0, c0] = STOPS[i - 1];
    if (x <= t1) {
      const w = (x - t0) / (t1 - t0);
      return [0, 1, 2].map((k) => (c0[k] + w * (c1[k] - c0[k])) / 255) as [number, number, number];
    }
  }
  const last = STOPS[STOPS.length - 1][1];
  return [last[0] / 255, last[1] / 255, last[2] / 255];
}

export const COLORBAR_CSS = `linear-gradient(90deg, ${STOPS.map(
  ([t, c]) => `rgb(${c[0]},${c[1]},${c[2]}) ${t * 100}%`,
).join(", ")})`;
