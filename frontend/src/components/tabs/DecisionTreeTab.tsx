import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { ConfusionMatrix } from '../ConfusionMatrix';
import { PlotlyChart } from '../PlotlyChart';
import { TreeVisualizer } from '../TreeVisualizer';

interface DecisionTreeTabProps {
  data: any;
  theme: ThemeType;
}

export const DecisionTreeTab: React.FC<DecisionTreeTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Training Assignment 6B Decision Tree sweeps, pruning path, and GridSearchCV...</div>;
  }

  const a6b = data.assignment_6b;
  const m = a6b.metrics;
  const topFeats = (a6b.feature_importance || []).slice(0, 14).slice().reverse();

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 6B — Decision Tree Classification & Hyperparameter Optimization</h2>
            <p className="card-sub">
              Best GridSearchCV Params: {JSON.stringify(a6b.best_hyperparameters)} · Tree Depth: {a6b.tree_depth} · Leaves:{' '}
              {a6b.tree_n_leaves}
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a6b.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Tuned Accuracy</span><strong>{(m.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Balanced Acc</span><strong>{(m.balanced_accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Precision (W)</span><strong>{m.precision_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Recall (W)</span><strong>{m.recall_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Weighted F1</span><strong>{m.f1_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>5-Fold CV F1</span><strong>{a6b.best_cv_f1.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Best CCP Alpha</span><strong>{a6b.best_ccp_alpha}</strong></div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={350}
            data={[
              {
                type: 'bar',
                name: 'Initial Tree',
                x: ['Accuracy', 'Balanced Acc', 'Precision', 'Recall', 'Weighted F1'],
                y: [
                  a6b.initial_metrics.accuracy,
                  a6b.initial_metrics.balanced_accuracy,
                  a6b.initial_metrics.precision_weighted,
                  a6b.initial_metrics.recall_weighted,
                  a6b.initial_metrics.f1_weighted,
                ],
                marker: { color: '#64748b' },
              },
              {
                type: 'bar',
                name: 'Tuned Tree (GridSearchCV)',
                x: ['Accuracy', 'Balanced Acc', 'Precision', 'Recall', 'Weighted F1'],
                y: [m.accuracy, m.balanced_accuracy, m.precision_weighted, m.recall_weighted, m.f1_weighted],
                marker: { color: '#10b981' },
              },
            ]}
            layout={{
              title: { text: '6B: Initial vs Tuned Decision Tree Performance', font: { size: 14 } },
              barmode: 'group',
              yaxis: { title: 'Score', range: [0, 1.05] },
            }}
          />

          <ConfusionMatrix
            matrix={a6b.confusion_matrix}
            classes={a6b.classes}
            title="6B: Tuned Decision Tree Confusion Matrix"
            theme={theme}
            height={350}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Gini vs Entropy & Max Depth Effect</h2>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={330}
            data={[
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Accuracy vs Max Depth',
                x: a6b.depth_study.map((d: any) => d.max_depth),
                y: a6b.depth_study.map((d: any) => d.accuracy),
                line: { color: '#06b6d4', width: 2.5 },
              },
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Weighted F1 vs Max Depth',
                x: a6b.depth_study.map((d: any) => d.max_depth),
                y: a6b.depth_study.map((d: any) => d.f1_weighted),
                line: { color: '#f59e0b', width: 2.5 },
              },
            ]}
            layout={{
              xaxis: { title: 'max_depth' },
              yaxis: { title: 'Test Score' },
            }}
          />
          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Criterion</th>
                  <th>Accuracy</th>
                  <th>Balanced Acc</th>
                  <th>Weighted F1</th>
                </tr>
              </thead>
              <tbody>
                {a6b.criterion_study.map((c: any) => (
                  <tr key={c.criterion}>
                    <td><strong>{c.criterion.toUpperCase()}</strong></td>
                    <td>{(c.accuracy * 100).toFixed(2)}%</td>
                    <td>{(c.balanced_accuracy * 100).toFixed(2)}%</td>
                    <td><strong>{c.f1_weighted.toFixed(4)}</strong></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Cost-Complexity Pruning (ccp_alpha) & Min Split/Leaf</h2>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={330}
            data={[
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Mean 5-Fold CV F1',
                x: a6b.pruning_study.map((p: any) => p.ccp_alpha),
                y: a6b.pruning_study.map((p: any) => p.mean_cv_f1),
                line: { color: '#a855f7', width: 2.5 },
              },
            ]}
            layout={{
              title: { text: 'Cost-Complexity Pruning Path (ccp_alpha vs CV F1)', font: { size: 13 } },
              xaxis: { title: 'ccp_alpha' },
              yaxis: { title: 'Mean 5-Fold CV F1' },
            }}
          />
          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>min_samples_split</th>
                  <th>Acc</th>
                  <th>F1</th>
                  <th>min_samples_leaf</th>
                  <th>Acc</th>
                  <th>F1</th>
                </tr>
              </thead>
              <tbody>
                {a6b.split_study.map((sp: any, idx: number) => {
                  const lf = a6b.leaf_study[idx];
                  return (
                    <tr key={sp.min_samples_split}>
                      <td>{sp.min_samples_split}</td>
                      <td>{(sp.accuracy * 100).toFixed(1)}%</td>
                      <td>{sp.f1_weighted.toFixed(3)}</td>
                      <td>{lf ? lf.min_samples_leaf : '—'}</td>
                      <td>{lf ? `${(lf.accuracy * 100).toFixed(1)}%` : '—'}</td>
                      <td>{lf ? lf.f1_weighted.toFixed(3) : '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Tuned Decision Tree Top Feature Importances</h2>
          </div>
        </div>
        <PlotlyChart
          theme={theme}
          height={380}
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: topFeats.map((f: any) => f.importance),
              y: topFeats.map((f: any) => f.feature),
              marker: { color: '#10b981' },
              text: topFeats.map((f: any) => f.importance.toFixed(4)),
              textposition: 'outside',
            },
          ]}
          layout={{
            margin: { t: 20, r: 60, b: 40, l: 150 },
            xaxis: { title: 'Gini / Entropy Feature Importance' },
          }}
        />
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Decision Tree Rule Hierarchy Visualization (Top 3 Levels)</h2>
            <p className="card-sub">Interactive split thresholds learned by the GridSearchCV tuned tree</p>
          </div>
        </div>
        <TreeVisualizer tree={a6b.tree_structure} />
      </div>
    </div>
  );
};
