import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { ConfusionMatrix } from '../ConfusionMatrix';
import { PlotlyChart } from '../PlotlyChart';

interface PcaAnalysisTabProps {
  data: any;
  theme: ThemeType;
}

export const PcaAnalysisTab: React.FC<PcaAnalysisTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Computing PCA Scree Plot and Assignment 2B models...</div>;
  }

  const a2b = data.assignment_2b;
  const m = a2b.metrics;
  const scree = a2b.scree_plot;
  const sweep = a2b.component_sweep;
  const sc2d = a2b.pca_2d_scatter;

  const uniqueLabels: string[] = Array.from(new Set(sc2d.label));

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 2B — Logistic Regression With PCA</h2>
            <p className="card-sub">
              Compressed {a2b.original_features} features → {a2b.selected_components} components (retaining{' '}
              {(a2b.selected_explained_variance * 100).toFixed(2)}% variance; 95% threshold at {a2b.components_for_95_variance} PCs)
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a2b.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Selected PCs</span><strong>{a2b.selected_components} / {a2b.original_features}</strong></div>
          <div className="metric-chip"><span>Variance Kept</span><strong>{(a2b.selected_explained_variance * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Accuracy</span><strong>{(m.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Weighted F1</span><strong>{m.f1_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Macro OvR AUC</span><strong>{m.roc_auc !== null ? m.roc_auc.toFixed(4) : 'N/A'}</strong></div>
          <div className="metric-chip"><span>5-Fold CV F1</span><strong>{a2b.cv_f1_mean.toFixed(4)}</strong></div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={380}
            data={[
              {
                type: 'bar',
                name: 'Individual Variance %',
                x: scree.map((s: any) => s.component),
                y: scree.map((s: any) => s.explained_variance_pct),
                marker: { color: '#06b6d4' },
              },
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Cumulative Variance %',
                x: scree.map((s: any) => s.component),
                y: scree.map((s: any) => s.cumulative_variance_pct),
                yaxis: 'y2',
                line: { color: '#f59e0b', width: 2.5 },
              },
            ]}
            layout={{
              title: { text: '2B: PCA Explained Variance Scree Plot', font: { size: 14 } },
              xaxis: { title: 'Principal Component', tickangle: -35 },
              yaxis: { title: 'Individual Variance (%)' },
              yaxis2: { title: 'Cumulative Variance (%)', overlaying: 'y', side: 'right', range: [0, 108] },
            }}
          />

          <PlotlyChart
            theme={theme}
            height={380}
            data={uniqueLabels.map((lbl) => {
              const idxs = sc2d.label
                .map((v: string, i: number) => (v === lbl ? i : -1))
                .filter((i: number) => i >= 0);
              return {
                type: 'scatter',
                mode: 'markers',
                name: lbl,
                x: idxs.map((i: number) => sc2d.pc1[i]),
                y: idxs.map((i: number) => sc2d.pc2[i]),
                marker: { size: 6, opacity: 0.68 },
              };
            })}
            layout={{
              title: { text: '2B: PCA 2D Projection Colored by Next-Hour AQI Category', font: { size: 14 } },
              xaxis: { title: 'Principal Component 1 (PC1)' },
              yaxis: { title: 'Principal Component 2 (PC2)' },
            }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Component Count Sweep vs Accuracy & F1</h2>
              <p className="card-sub">Evaluating compression trade-offs across component counts</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={350}
            data={[
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Accuracy',
                x: sweep.map((r: any) => r.n_components),
                y: sweep.map((r: any) => r.accuracy),
                line: { color: '#06b6d4', width: 2.5 },
              },
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Weighted F1',
                x: sweep.map((r: any) => r.n_components),
                y: sweep.map((r: any) => r.f1_weighted),
                line: { color: '#10b981', width: 2.5 },
              },
            ]}
            layout={{
              xaxis: { title: 'Number of Principal Components' },
              yaxis: { title: 'Score' },
            }}
          />
        </div>

        <div className="card">
          <ConfusionMatrix
            matrix={a2b.confusion_matrix}
            classes={a2b.classes}
            title={`2B: Logistic Regression + PCA (n=${a2b.selected_components}) Confusion Matrix`}
            theme={theme}
            height={380}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 2A (No PCA) vs Assignment 2B (With PCA) Metric Comparison</h2>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>2A: Without PCA</th>
                <th>2B: With PCA (n={a2b.selected_components})</th>
                <th>Delta (2B − 2A)</th>
              </tr>
            </thead>
            <tbody>
              {a2b.comparison_with_2a.map((r: any) => (
                <tr key={r.metric}>
                  <td><strong>{r.metric}</strong></td>
                  <td>{r.without_pca_2a !== null ? r.without_pca_2a.toFixed(4) : 'N/A'}</td>
                  <td>{r.with_pca_2b !== null ? r.with_pca_2b.toFixed(4) : 'N/A'}</td>
                  <td style={{ color: (r.delta || 0) >= 0 ? 'var(--accent-emerald)' : 'var(--accent-secondary)', fontWeight: 700 }}>
                    {r.delta !== null ? `${r.delta >= 0 ? '+' : ''}${r.delta.toFixed(4)}` : 'N/A'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
