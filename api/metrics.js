const fs = require('fs');
const path = require('path');

const ALLOWED_MODULES = new Set([
  'leaderboard',
  'regression',
  'classification_pca',
  'knn',
  'kmeans',
  'svm',
  'naive_bayes',
  'decision_tree',
  'feature_importance',
]);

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
    const mod = ALLOWED_MODULES.has(req.query?.module) ? req.query.module : 'leaderboard';
    const mode = req.query?.mode === 'sample' ? 'sample' : 'full';
    const filePath = resolveResultsFile(`${mod}.json`);
    const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    return res.status(200).json({ mode, module: mod, data: data[mode] || data.full });
  } catch (err) {
    return res.status(500).json({ error: 'Failed to load metrics', detail: String(err) });
  }
};
