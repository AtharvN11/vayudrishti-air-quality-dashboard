import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { ConfusionMatrix } from '../ConfusionMatrix';
import { PlotlyChart } from '../PlotlyChart';

interface KnnComparisonTabProps {
  data: any;
  theme: ThemeType;
}

export const KnnComparisonTab: React.FC<KnnComparisonTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Running Assignments 3A (Unscaled KNN) and 3B (StandardScaled KNN)...</div>;
  }

  const a3a = data.assignment_3a;
  const a3b = data.assignment_3b;
  const metrics = a3a.distance_metrics as string[];

  const makeCurves = (rows: any[]) =>
    metrics.map((m) => {
      const sub = rows.filter((r) => r.metric === m);
      return {
        type: 'scatter',
        mode: 'lines+markers',
        name: m,
        x: sub.map((r) => r.k),
        y: sub.map((r) => r.accuracy),
      };
    });

  const repRows = Object.entries(a3b.classification_report || {}).filter(
    ([k]) => !['accuracy', 'macro avg', 'weighted avg'].includes(k)
  );

  return (
    <div className="section-stack">
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Assignment 3A — KNN Without Standard Scaling</h2>
              <p className="card-sub">
                Best: K={a3a.best_config.k}, Metric={a3a.best_config.metric} · Accuracy={(a3a.metrics.accuracy * 100).toFixed(2)}%
              </p>
            </div>
          </div>
          <div className="pipeline-banner" style={{ marginBottom: 10 }}>{a3a.preprocessing}</div>
          <PlotlyChart
            theme={theme}
            height={340}
            data={makeCurves(a3a.grid_results)}
            layout={{
              title: { text: '3A: Unscaled KNN Accuracy vs K (4 Distance Metrics)', font: { size: 14 } },
              xaxis: { title: 'Number of Neighbors (K)', dtick: 2 },
              yaxis: { title: 'Test Accuracy' },
            }}
          />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Assignment 3B — KNN With Standard Scaling</h2>
              <p className="card-sub">
                Best: K={a3b.best_config.k}, Metric={a3b.best_config.metric} · Accuracy={(a3b.metrics.accuracy * 100).toFixed(2)}% (Δ{' '}
                {a3b.accuracy_delta >= 0 ? '+' : ''}
                {(a3b.accuracy_delta * 100).toFixed(2)}%)
              </p>
            </div>
          </div>
          <div className="pipeline-banner" style={{ marginBottom: 10 }}>{a3b.preprocessing}</div>
          <PlotlyChart
            theme={theme}
            height={340}
            data={makeCurves(a3b.grid_results)}
            layout={{
              title: { text: '3B: StandardScaled KNN Accuracy vs K (4 Distance Metrics)', font: { size: 14 } },
              xaxis: { title: 'Number of Neighbors (K)', dtick: 2 },
              yaxis: { title: 'Test Accuracy' },
            }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Before vs After Standard Scaling Comparison</h2>
              <p className="card-sub">Best accuracy per distance metric before (3A) and after (3B) training-only StandardScaler</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={350}
            data={[
              {
                type: 'bar',
                name: '3A: Unscaled',
                x: a3b.before_after_scaling.map((r: any) => r.metric.toUpperCase()),
                y: a3b.before_after_scaling.map((r: any) => r.unscaled_best_accuracy),
                marker: { color: '#f59e0b' },
              },
              {
                type: 'bar',
                name: '3B: StandardScaled',
                x: a3b.before_after_scaling.map((r: any) => r.metric.toUpperCase()),
                y: a3b.before_after_scaling.map((r: any) => r.scaled_best_accuracy),
                marker: { color: '#10b981' },
              },
            ]}
            layout={{
              barmode: 'group',
              xaxis: { title: 'Distance Metric' },
              yaxis: { title: 'Best Test Accuracy' },
            }}
          />
        </div>

        <div className="card">
          <ConfusionMatrix
            matrix={a3b.confusion_matrix}
            classes={a3b.classes}
            title={`3B: Scaled KNN Confusion Matrix (K=${a3b.best_config.k}, ${a3b.best_config.metric})`}
            theme={theme}
            height={380}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">3B Scaled KNN Class-Wise Results</h2>
          </div>
        </div>
        <div className="metric-chip-row">
          <div className="metric-chip"><span>Best K</span><strong>{a3b.best_config.k}</strong></div>
          <div className="metric-chip"><span>Best Metric</span><strong>{a3b.best_config.metric}</strong></div>
          <div className="metric-chip"><span>Accuracy</span><strong>{(a3b.metrics.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Precision (W)</span><strong>{a3b.metrics.precision_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Recall (W)</span><strong>{a3b.metrics.recall_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>F1-Score (W)</span><strong>{a3b.metrics.f1_weighted.toFixed(4)}</strong></div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>NAQI Category</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Support</th>
              </tr>
            </thead>
            <tbody>
              {repRows.map(([cls, vals]: [string, any]) => (
                <tr key={cls}>
                  <td><strong>{cls}</strong></td>
                  <td>{Number(vals.precision).toFixed(4)}</td>
                  <td>{Number(vals.recall).toFixed(4)}</td>
                  <td><strong>{Number(vals['f1-score']).toFixed(4)}</strong></td>
                  <td>{vals.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
