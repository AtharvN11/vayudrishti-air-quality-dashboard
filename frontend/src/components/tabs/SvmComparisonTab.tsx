import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { ConfusionMatrix } from '../ConfusionMatrix';
import { PlotlyChart } from '../PlotlyChart';

interface SvmComparisonTabProps {
  svmData: any;
  regressionData: any;
  theme: ThemeType;
}

export const SvmComparisonTab: React.FC<SvmComparisonTabProps> = ({ svmData, regressionData, theme }) => {
  if (!svmData) {
    return <div className="loading-box">Training Assignment 5A SVM across Linear, Poly, RBF, Sigmoid kernels...</div>;
  }

  const a5a = svmData.assignment_5a;
  const m = a5a.metrics;
  const kernels = a5a.kernel_summary;

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 5A — Support Vector Machine (SVM) Kernel Comparison</h2>
            <p className="card-sub">
              Linear, Polynomial, RBF & Sigmoid kernels across C & gamma (stratified sample n={a5a.train_sample_size}) · Best:{' '}
              {a5a.best_config.kernel.toUpperCase()} (C={a5a.best_config.C}, γ={a5a.best_config.gamma})
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a5a.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Best Kernel</span><strong>{a5a.best_config.kernel.toUpperCase()}</strong></div>
          <div className="metric-chip"><span>Accuracy</span><strong>{(m.accuracy * 100).toFixed(2)}%</strong></div>
          <div className="metric-chip"><span>Weighted Precision</span><strong>{m.precision_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Weighted Recall</span><strong>{m.recall_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Weighted F1</span><strong>{m.f1_weighted.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>5-Fold CV F1</span><strong>{a5a.cv_f1_mean.toFixed(4)}</strong></div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'bar',
                name: 'Best Test Accuracy',
                x: kernels.map((k: any) => k.kernel.toUpperCase()),
                y: kernels.map((k: any) => k.accuracy),
                marker: { color: '#06b6d4' },
              },
              {
                type: 'bar',
                name: 'Best Weighted F1',
                x: kernels.map((k: any) => k.kernel.toUpperCase()),
                y: kernels.map((k: any) => k.f1_weighted),
                marker: { color: '#f59e0b' },
              },
            ]}
            layout={{
              title: { text: '5A: SVM Best Performance by Kernel', font: { size: 14 } },
              barmode: 'group',
              xaxis: { title: 'SVM Kernel' },
              yaxis: { title: 'Score' },
            }}
          />

          <ConfusionMatrix
            matrix={a5a.confusion_matrix}
            classes={a5a.classes}
            title={`5A: Best SVM (${a5a.best_config.kernel.toUpperCase()}) Confusion Matrix`}
            theme={theme}
            height={380}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Full SVM Grid Search Matrix (Training Time & Generalization Gap)</h2>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Kernel</th>
                <th>C</th>
                <th>Gamma</th>
                <th>Train Acc</th>
                <th>Test Acc</th>
                <th>Precision (W)</th>
                <th>Recall (W)</th>
                <th>F1-Score (W)</th>
                <th>Gen. Gap</th>
                <th>Train Time</th>
              </tr>
            </thead>
            <tbody>
              {a5a.grid_results.map((r: any, idx: number) => (
                <tr key={idx}>
                  <td><strong>{r.kernel.toUpperCase()}</strong></td>
                  <td>{r.C}</td>
                  <td>{r.gamma}</td>
                  <td>{(r.train_accuracy * 100).toFixed(2)}%</td>
                  <td><strong>{(r.accuracy * 100).toFixed(2)}%</strong></td>
                  <td>{r.precision_weighted.toFixed(4)}</td>
                  <td>{r.recall_weighted.toFixed(4)}</td>
                  <td><strong>{r.f1_weighted.toFixed(4)}</strong></td>
                  <td>{r.generalization_gap.toFixed(4)}</td>
                  <td>{r.training_time_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {regressionData?.assignment_5b && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Assignment 5B Summary — Support Vector Regression (SVR)</h2>
              <p className="card-sub">
                Best SVR: {regressionData.assignment_5b.best_config.kernel.toUpperCase()} (C={regressionData.assignment_5b.best_config.C}, γ={regressionData.assignment_5b.best_config.gamma}) ·
                Test R² = {regressionData.assignment_5b.test_metrics.r2.toFixed(4)}, RMSE = {regressionData.assignment_5b.test_metrics.rmse.toFixed(2)} (full plots on Regression tab)
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
