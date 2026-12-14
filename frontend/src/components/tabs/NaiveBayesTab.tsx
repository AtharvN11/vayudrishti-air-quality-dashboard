import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { ConfusionMatrix } from '../ConfusionMatrix';
import { PlotlyChart } from '../PlotlyChart';

interface NaiveBayesTabProps {
  data: any;
  theme: ThemeType;
}

export const NaiveBayesTab: React.FC<NaiveBayesTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Training Assignment 6A Gaussian Naive Bayes...</div>;
  }

  const a6a = data.assignment_6a;
  const m = a6a.metrics;
  const base = a6a.baseline_metrics;

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 6A — Gaussian Naive Bayes vs Majority-Class Baseline</h2>
            <p className="card-sub">
              Majority class in training set: <strong>{a6a.majority_class}</strong> · Outperforms baseline:{' '}
              <strong>{a6a.outperforms_baseline ? 'Yes' : 'No'}</strong>
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a6a.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Accuracy</span><strong>{(m.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Baseline Acc</span><strong>{(base.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Balanced Acc</span><strong>{(m.balanced_accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Precision (W)</span><strong>{m.precision_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Recall (W)</span><strong>{m.recall_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>F1-Score (W)</span><strong>{m.f1_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>ROC-AUC</span><strong>{m.roc_auc !== null ? m.roc_auc.toFixed(4) : 'N/A'}</strong></div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'bar',
                name: 'Gaussian Naive Bayes',
                x: a6a.baseline_comparison.map((r: any) => r.metric),
                y: a6a.baseline_comparison.map((r: any) => r.gaussian_nb),
                marker: { color: '#06b6d4' },
              },
              {
                type: 'bar',
                name: 'Majority-Class Baseline',
                x: a6a.baseline_comparison.map((r: any) => r.metric),
                y: a6a.baseline_comparison.map((r: any) => r.majority_baseline),
                marker: { color: '#64748b' },
              },
            ]}
            layout={{
              title: { text: '6A: Gaussian NB vs Majority Baseline', font: { size: 14 } },
              barmode: 'group',
              yaxis: { title: 'Score', range: [0, 1.05] },
            }}
          />

          <ConfusionMatrix
            matrix={a6a.confusion_matrix}
            classes={a6a.classes}
            title="6A: Gaussian Naive Bayes Confusion Matrix"
            theme={theme}
            height={360}
          />
        </div>
      </div>
    </div>
  );
};
