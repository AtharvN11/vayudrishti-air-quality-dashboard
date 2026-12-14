import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { ConfusionMatrix } from '../ConfusionMatrix';
import { PlotlyChart } from '../PlotlyChart';

interface ClassificationTabProps {
  data: any;
  theme: ThemeType;
}

export const ClassificationTab: React.FC<ClassificationTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Training Assignment 2A Logistic Regression without PCA...</div>;
  }

  const a2a = data.assignment_2a;
  const m = a2a.metrics;
  const reportRows = Object.entries(a2a.classification_report || {}).filter(
    ([k]) => !['accuracy', 'macro avg', 'weighted avg'].includes(k)
  );

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 2A — Logistic Regression Without PCA</h2>
            <p className="card-sub">Multi-class next-hour NAQI severity prediction using full standardized pollutant + weather feature space</p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a2a.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Accuracy</span><strong>{(m.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Balanced Acc</span><strong>{(m.balanced_accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Precision (W)</span><strong>{m.precision_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Recall (W)</span><strong>{m.recall_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>F1-Score (W)</span><strong>{m.f1_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Macro OvR AUC</span><strong>{m.roc_auc !== null ? m.roc_auc.toFixed(4) : 'N/A'}</strong></div>
          <div className="metric-chip"><span>5-Fold CV F1</span><strong>{a2a.cv_f1_mean.toFixed(4)}</strong></div>
        </div>

        <div className="grid-2">
          <ConfusionMatrix
            matrix={a2a.confusion_matrix}
            classes={a2a.classes}
            title="2A: Logistic Regression Confusion Matrix"
            theme={theme}
          />

          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'lines',
                name: `LogReg No PCA (AUC=${a2a.roc_curve.auc.toFixed(4)})`,
                x: a2a.roc_curve.fpr,
                y: a2a.roc_curve.tpr,
                line: { color: '#06b6d4', width: 3 },
              },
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
              title: { text: '2A: Macro-Averaged OvR ROC Curve', font: { size: 14 } },
              xaxis: { title: 'False Positive Rate' },
              yaxis: { title: 'True Positive Rate' },
            }}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Class-Wise Classification Report (6 NAQI Categories)</h2>
            <p className="card-sub">Precision, Recall, F1-Score, and Test Support per Air Quality Category</p>
          </div>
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
              {reportRows.map(([cls, vals]: [string, any]) => (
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
