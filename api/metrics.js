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

module.exports = function handler(req, res) {
  try {
    const mod = ALLOWED_MODULES.has(req.query?.module) ? req.query.module : 'leaderboard';
    const mode = req.query?.mode === 'sample' ? 'sample' : 'full';
    const filePath = path.join(process.cwd(), 'public', 'results', `${mod}.json`);
    const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    return res.status(200).json({ mode, module: mod, data: data[mode] || data.full });
  } catch (err) {
    return res.status(500).json({ error: 'Failed to load metrics', detail: String(err) });
  }
};
