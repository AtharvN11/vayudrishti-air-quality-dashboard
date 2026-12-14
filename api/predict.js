const fs = require('fs');
const path = require('path');

function resolveResultsFile(filename) {
  const candidates = [
    path.resolve(__dirname, '..', 'public', 'results', filename),
    path.join(process.cwd(), 'public', 'results', filename),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return candidates[0];
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function traverseTree(node, featMap) {
  if (node.is_leaf || !node.feature) {
    const counts = node.class_counts || [];
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    return {
      predicted_class: node.predicted_class,
      probs: counts.map((c) => Number((c / total).toFixed(4))),
    };
  }
  const val = featMap[node.feature] ?? 0;
  return val <= node.threshold ? traverseTree(node.left, featMap) : traverseTree(node.right, featMap);
}

module.exports = function handler(req, res) {
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Use POST /api/predict' });
  }
  try {
    const body = typeof req.body === 'string' ? JSON.parse(req.body) : req.body || {};
    const mode = body.mode === 'sample' ? 'sample' : 'full';
    const wPath = resolveResultsFile('model_weights.json');
    const w = JSON.parse(fs.readFileSync(wPath, 'utf8'))[mode];

    const feats = w.clf_features;
    const xRaw = feats.map((name, i) => {
      const rawVal = body[name] ?? body[name.replace('.', '_')] ?? null;
      return rawVal !== null && rawVal !== undefined && !Number.isNaN(Number(rawVal))
        ? Number(rawVal)
        : w.clf_imputer_medians[i];
    });

    const xScaled = xRaw.map((v, i) => (v - w.clf_scaler_mean[i]) / (w.clf_scaler_scale[i] || 1));

    const logits = w.lr_2a_coef.map(
      (row, cIdx) => row.reduce((acc, coef, fIdx) => acc + coef * xScaled[fIdx], w.lr_2a_intercept[cIdx])
    );
    const lrProbs = softmax(logits);
    const lrMaxIdx = lrProbs.indexOf(Math.max(...lrProbs));

    const featMap = {};
    feats.forEach((f, i) => {
      featMap[f] = xRaw[i];
    });
    const dtOut = traverseTree(w.dt_tuned_tree, featMap);

    const reg = w.aqi_regression;
    const xRegScaled = reg.features.map((name, i) => {
      const rawVal = body[name] ?? body[name.replace('.', '_')] ?? null;
      const val =
        rawVal !== null && rawVal !== undefined && !Number.isNaN(Number(rawVal))
          ? Number(rawVal)
          : reg.imputer_medians[i];
      return (val - reg.scaler_mean[i]) / (reg.scaler_scale[i] || 1);
    });
    const predAqi = Math.max(
      0,
      reg.multi_lr_coef.reduce((acc, coef, i) => acc + coef * xRegScaled[i], reg.multi_lr_intercept)
    );

    const lrProbMap = {};
    const dtProbMap = {};
    w.clf_classes.forEach((cls, idx) => {
      lrProbMap[cls] = Number(lrProbs[idx].toFixed(4));
      dtProbMap[cls] = dtOut.probs[idx] ?? 0;
    });

    return res.status(200).json({
      mode,
      source: 'vercel-serverless-precomputed-weights',
      predicted_aqi: Number(predAqi.toFixed(1)),
      classification_predictions: {
        decision_tree_tuned: {
          predicted_category: dtOut.predicted_class,
          probabilities: dtProbMap,
        },
        logistic_regression_2a: {
          predicted_category: w.clf_classes[lrMaxIdx],
          probabilities: lrProbMap,
        },
      },
    });
  } catch (err) {
    return res.status(500).json({ error: 'Prediction failed', detail: String(err) });
  }
};
