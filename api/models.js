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

module.exports = function handler(req, res) {
  try {
    const mode = req.query?.mode === 'sample' ? 'sample' : 'full';
    const lbPath = resolveResultsFile('leaderboard.json');
    const wPath = resolveResultsFile('model_weights.json');
    const lb = JSON.parse(fs.readFileSync(lbPath, 'utf8'))[mode];
    const weights = JSON.parse(fs.readFileSync(wPath, 'utf8'))[mode];

    return res.status(200).json({
      mode,
      best_classification_model: lb.best_classification_model,
      best_regression_model: lb.best_regression_model,
      classification_models: lb.classification_leaderboard.map((m) => ({
        rank: m.rank,
        assignment: m.assignment,
        model: m.model,
        accuracy: m.accuracy,
        f1_score: m.f1_score,
      })),
      regression_models: lb.regression_leaderboard,
      inference_features: weights.clf_features,
      classes: weights.clf_classes,
    });
  } catch (err) {
    return res.status(500).json({ error: 'Failed to load models', detail: String(err) });
  }
};
