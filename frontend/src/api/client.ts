import type {
  CompactDailyRecords,
  DailySummary,
  DecodedDailyRow,
  LeaderboardData,
  ModeType,
} from '../types/dashboard';

const jsonCache = new Map<string, Promise<any>>();

function fetchResultJson<T = any>(filename: string): Promise<T> {
  if (!jsonCache.has(filename)) {
    const p = fetch(`/results/${filename}`).then((res) => {
      if (!res.ok) throw new Error(`Failed to load /results/${filename} (HTTP ${res.status})`);
      return res.json();
    });
    jsonCache.set(filename, p);
  }
  return jsonCache.get(filename)!;
}

export async function loadSummaryBundle(): Promise<{
  generated_at: string;
  full: DailySummary;
  sample: DailySummary;
  data_dictionary: any[];
  naqi_breakpoints: any[];
}> {
  return fetchResultJson('summary.json');
}

export async function loadModuleResult<T = any>(moduleName: string, mode: ModeType): Promise<T> {
  const bundle = await fetchResultJson<Record<ModeType, T>>(`${moduleName}.json`);
  return bundle[mode] || bundle.full;
}

export async function loadLeaderboard(mode: ModeType): Promise<LeaderboardData> {
  return loadModuleResult<LeaderboardData>('leaderboard', mode);
}

export async function loadDailyRecords(): Promise<DecodedDailyRow[]> {
  const compact = await fetchResultJson<CompactDailyRecords>('daily_records.json');
  return compact.rows.map((r) => ({
    city: compact.cities[r[0] as number] || 'Unknown',
    date: String(r[1]),
    'PM2.5': r[2] as number | null,
    PM10: r[3] as number | null,
    NO2: r[4] as number | null,
    CO: r[5] as number | null,
    SO2: r[6] as number | null,
    O3: r[7] as number | null,
    AQI: Number(r[8]),
    AQI_Bucket: compact.buckets[r[9] as number] || 'Moderate',
  }));
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function traverseTree(node: any, featMap: Record<string, number>): { predicted_class: string; probs: number[] } {
  if (node.is_leaf || !node.feature) {
    const counts: number[] = node.class_counts || [];
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    return {
      predicted_class: node.predicted_class,
      probs: counts.map((c) => Number((c / total).toFixed(4))),
    };
  }
  const val = featMap[node.feature] ?? 0;
  return val <= node.threshold ? traverseTree(node.left, featMap) : traverseTree(node.right, featMap);
}

export async function predictWithVercelOrWeights(payload: Record<string, any>): Promise<any> {
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const ct = res.headers.get('content-type') || '';
      if (ct.includes('application/json')) {
        return await res.json();
      }
    }
  } catch {
    // Fallback cleanly to exact precomputed weights below when running pure Vite static dev/preview
  }

  const mode: ModeType = payload.mode === 'sample' ? 'sample' : 'full';
  const weightsBundle = await fetchResultJson<Record<ModeType, any>>('model_weights.json');
  const w = weightsBundle[mode] || weightsBundle.full;

  const feats: string[] = w.clf_features;
  const xRaw = feats.map((name, i) => {
    const rawVal = payload[name] ?? payload[name.replace('.', '_')] ?? null;
    return rawVal !== null && rawVal !== undefined && !Number.isNaN(Number(rawVal))
      ? Number(rawVal)
      : w.clf_imputer_medians[i];
  });
  const xScaled = xRaw.map((v, i) => (v - w.clf_scaler_mean[i]) / (w.clf_scaler_scale[i] || 1));

  const logits: number[] = w.lr_2a_coef.map((row: number[], cIdx: number) =>
    row.reduce((acc: number, coef: number, fIdx: number) => acc + coef * xScaled[fIdx], w.lr_2a_intercept[cIdx])
  );
  const lrProbs = softmax(logits);
  const lrMaxIdx = lrProbs.indexOf(Math.max(...lrProbs));

  const featMap: Record<string, number> = {};
  feats.forEach((f, i) => {
    featMap[f] = xRaw[i];
  });
  const dtOut = traverseTree(w.dt_tuned_tree, featMap);

  const reg = w.aqi_regression;
  const xRegScaled = reg.features.map((name: string, i: number) => {
    const rawVal = payload[name] ?? payload[name.replace('.', '_')] ?? null;
    const val =
      rawVal !== null && rawVal !== undefined && !Number.isNaN(Number(rawVal))
        ? Number(rawVal)
        : reg.imputer_medians[i];
    return (val - reg.scaler_mean[i]) / (reg.scaler_scale[i] || 1);
  });
  const predAqi = Math.max(
    0,
    reg.multi_lr_coef.reduce((acc: number, coef: number, i: number) => acc + coef * xRegScaled[i], reg.multi_lr_intercept)
  );

  const lrProbMap: Record<string, number> = {};
  const dtProbMap: Record<string, number> = {};
  w.clf_classes.forEach((cls: string, idx: number) => {
    lrProbMap[cls] = Number(lrProbs[idx].toFixed(4));
    dtProbMap[cls] = dtOut.probs[idx] ?? 0;
  });

  return {
    mode,
    source: 'client-side-precomputed-weights',
    predicted_aqi: Number(predAqi.toFixed(1)),
    classification_predictions: {
      decision_tree_tuned: { predicted_category: dtOut.predicted_class, probabilities: dtProbMap },
      logistic_regression_2a: { predicted_category: w.clf_classes[lrMaxIdx], probabilities: lrProbMap },
    },
  };
}
