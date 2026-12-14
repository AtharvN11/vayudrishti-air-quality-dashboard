import React from 'react';
import type { LeaderboardData, ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';

interface LeaderboardTabProps {
  data: LeaderboardData | null;
  theme: ThemeType;
}

export const LeaderboardTab: React.FC<LeaderboardTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Compiling Grand ML Model Leaderboard...</div>;
  }

  const clf = data.classification_leaderboard;
  const reg = data.regression_leaderboard;

  const radarModels = clf.slice(0, 6);
  const radarMetrics = ['Accuracy', 'Balanced Acc', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'];

  const rocModels = clf.filter((m) => m.roc_curve !== null);

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Classification Model Leaderboard (Ranked by Weighted F1)</h2>
            <p className="card-sub">
              Champion Classifier: <strong>{data.best_classification_model}</strong> (F1 = {data.best_classification_f1.toFixed(4)})
            </p>
          </div>
        </div>

        <div className="table-wrap" style={{ marginBottom: 16 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Assignment</th>
                <th>Model Architecture</th>
                <th>Accuracy</th>
                <th>Balanced Acc</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Weighted F1</th>
                <th>ROC-AUC</th>
                <th>5-Fold CV F1</th>
              </tr>
            </thead>
            <tbody>
              {clf.map((r) => (
                <tr key={r.assignment + r.model}>
                  <td><strong>{r.rank === 1 ? '🥇 #1' : r.rank === 2 ? '🥈 #2' : r.rank === 3 ? '🥉 #3' : `#${r.rank}`}</strong></td>
                  <td>{r.assignment}</td>
                  <td><strong>{r.model}</strong></td>
                  <td>{(r.accuracy * 100).toFixed(2)}%</td>
                  <td>{(r.balanced_accuracy * 100).toFixed(2)}%</td>
                  <td>{r.precision.toFixed(4)}</td>
                  <td>{r.recall.toFixed(4)}</td>
                  <td><strong>{r.f1_score.toFixed(4)}</strong></td>
                  <td>{r.roc_auc !== null ? r.roc_auc.toFixed(4) : 'N/A'}</td>
                  <td>{r.cv_f1_mean !== null ? r.cv_f1_mean.toFixed(4) : 'N/A'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={420}
            data={radarModels.map((m) => {
              const vals = [
                m.accuracy,
                m.balanced_accuracy,
                m.precision,
                m.recall,
                m.f1_score,
                m.roc_auc ?? m.f1_score,
              ];
              return {
                type: 'scatterpolar',
                r: [...vals, vals[0]],
                theta: [...radarMetrics, radarMetrics[0]],
                fill: 'toself',
                opacity: 0.55,
                name: `${m.assignment}: ${m.model.split('(')[0].trim()}`,
              };
            })}
            layout={{
              title: { text: 'Multi-Metric Radar Profile Across Classification Models', font: { size: 14 } },
              polar: { radialaxis: { visible: true, range: [0, 1] } },
              margin: { t: 50, b: 70, l: 40, r: 40 },
            }}
          />

          <PlotlyChart
            theme={theme}
            height={420}
            data={[
              ...rocModels.map((m) => ({
                type: 'scatter',
                mode: 'lines',
                name: `${m.assignment} (AUC=${m.roc_curve!.auc.toFixed(4)})`,
                x: m.roc_curve!.fpr,
                y: m.roc_curve!.tpr,
                line: { width: 2.3 },
              })),
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Random Baseline (AUC=0.50)',
                x: [0, 1],
                y: [0, 1],
                line: { color: '#64748b', dash: 'dot', width: 1.5 },
              },
            ]}
            layout={{
              title: { text: 'Combined Macro-OvR ROC Curves Overlay', font: { size: 14 } },
              xaxis: { title: 'False Positive Rate' },
              yaxis: { title: 'True Positive Rate' },
            }}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Regression Forecasting Leaderboard (Chronological Test Set)</h2>
            <p className="card-sub">
              Champion Regressor: <strong>{data.best_regression_model}</strong> (R² = {data.best_regression_r2.toFixed(4)})
            </p>
          </div>
        </div>
        <div className="grid-2">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Assignment</th>
                  <th>Model</th>
                  <th>R²</th>
                  <th>RMSE</th>
                  <th>MAE</th>
                  <th>MSE</th>
                </tr>
              </thead>
              <tbody>
                {reg.map((r) => (
                  <tr key={r.model}>
                    <td><strong>#{r.rank}</strong></td>
                    <td>{r.assignment}</td>
                    <td><strong>{r.model}</strong></td>
                    <td><strong>{r.r2.toFixed(4)}</strong></td>
                    <td>{r.rmse.toFixed(2)}</td>
                    <td>{r.mae.toFixed(2)}</td>
                    <td>{r.mse.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <PlotlyChart
            theme={theme}
            height={310}
            data={[
              {
                type: 'bar',
                name: 'Test R²',
                x: reg.map((r) => r.assignment),
                y: reg.map((r) => r.r2),
                marker: { color: '#06b6d4' },
                text: reg.map((r) => r.r2.toFixed(4)),
                textposition: 'outside',
              },
            ]}
            layout={{
              title: { text: 'Regression R² Score Comparison', font: { size: 14 } },
              yaxis: { title: 'Test R²', range: [0, 1.08] },
            }}
          />
        </div>
      </div>
    </div>
  );
};
