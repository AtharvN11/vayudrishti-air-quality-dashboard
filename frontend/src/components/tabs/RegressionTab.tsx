import React, { useState } from 'react';
import type { ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';

interface RegressionTabProps {
  data: any;
  theme: ThemeType;
}

const PREDICTOR_OPTIONS = ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3'];

export const RegressionTab: React.FC<RegressionTabProps> = ({ data, theme }) => {
  const [predictor, setPredictor] = useState<string>('PM2.5');
  const [target, setTarget] = useState<string>('AQI');

  if (!data || !data.variants) {
    return <div className="loading-box">Loading Assignments 1A, 1B, and 5B regression results...</div>;
  }

  const effectivePredictor = predictor === target ? (target === 'PM2.5' ? 'PM10' : 'PM2.5') : predictor;
  const variantKey = `${effectivePredictor}__${target}`;
  const variant = data.variants[variantKey] || data.variants[data.default_key];

  const a1a = variant.assignment_1a;
  const a1b = variant.assignment_1b;
  const a5b = variant.assignment_5b;

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Regression Selector (Assignments 1A, 1B & 5B — city_day.csv)</h2>
            <p className="card-sub">Switch predictor & target instantaneously across precomputed chronological 70/15/15 models</p>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12 }}>
          <div className="field-group">
            <label>1A / 1B Predictor Feature</label>
            <select className="select" value={effectivePredictor} onChange={(e) => setPredictor(e.target.value)}>
              {PREDICTOR_OPTIONS.filter((p) => p !== target).map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
          </div>
          <div className="field-group">
            <label>Regression Target</label>
            <select className="select" value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="AQI">AQI (CPCB Daily Index)</option>
              <option value="PM2.5">PM2.5 (µg/m³)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Assignment 1A */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 1A — Simple Linear Regression ({a1a.feature} → {a1a.target})</h2>
            <p className="card-sub">Straight-line fit with slope, intercept, R², RMSE, MAE & city/date point check</p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a1a.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Slope (m)</span><strong>{a1a.slope}</strong></div>
          <div className="metric-chip"><span>Intercept (c)</span><strong>{a1a.intercept}</strong></div>
          <div className="metric-chip"><span>Test R²</span><strong>{a1a.test_metrics.r2.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Test RMSE</span><strong>{a1a.test_metrics.rmse}</strong></div>
          <div className="metric-chip"><span>Test MAE</span><strong>{a1a.test_metrics.mae}</strong></div>
          <div className="metric-chip"><span>5-Fold TS-CV R²</span><strong>{a1a.cv_r2_mean}</strong></div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'markers',
                name: 'Actual Test Observations',
                x: a1a.scatter.x,
                y: a1a.scatter.y_actual,
                marker: { color: '#06b6d4', size: 5, opacity: 0.55 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: `Fitted Line (y = ${a1a.slope}x + ${a1a.intercept})`,
                x: a1a.scatter.line_x,
                y: a1a.scatter.line_y,
                line: { color: '#f59e0b', width: 3 },
              },
            ]}
            layout={{
              title: { text: `1A: ${a1a.feature} vs ${a1a.target}`, font: { size: 14 } },
              xaxis: { title: a1a.feature },
              yaxis: { title: a1a.target },
            }}
          />

          <div>
            <div className="card" style={{ background: 'var(--bg-elevated)', marginBottom: 12 }}>
              <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>Selected City & Date Prediction</h3>
              <div style={{ fontSize: '0.84rem', lineHeight: 1.65 }}>
                <div><strong>City:</strong> {a1a.city_prediction.city} · <strong>Date:</strong> {a1a.city_prediction.date}</div>
                <div><strong>Input ({a1a.city_prediction.feature_name}):</strong> {a1a.city_prediction.feature_value}</div>
                <div>
                  <strong>Predicted {a1a.target}:</strong> {a1a.city_prediction.predicted} |{' '}
                  <strong>Actual:</strong> {a1a.city_prediction.actual} (|err| = {a1a.city_prediction.absolute_error})
                </div>
                <div>
                  <strong>Regime:</strong> <span className="badge badge-good">{a1a.city_prediction.prediction_type}</span>{' '}
                  (Train range: {a1a.city_prediction.train_feature_range[0]} – {a1a.city_prediction.train_feature_range[1]})
                </div>
              </div>
            </div>

            <div className="table-wrap" style={{ maxHeight: 215 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>City</th>
                    <th>Date</th>
                    <th>Actual</th>
                    <th>Predicted</th>
                    <th>Residual</th>
                  </tr>
                </thead>
                <tbody>
                  {a1a.actual_vs_predicted_sample.slice(0, 10).map((r: any, idx: number) => (
                    <tr key={idx}>
                      <td>{r.city}</td>
                      <td>{r.date}</td>
                      <td>{r.actual}</td>
                      <td>{r.predicted}</td>
                      <td>{r.error}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      {/* Assignment 1B */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 1B — Polynomial Regression (Degrees 2, 3, 4)</h2>
            <p className="card-sub">{a1b.overfitting_analysis}</p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a1b.preprocessing}</div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'markers',
                name: 'Test Data',
                x: a1b.scatter_points.x,
                y: a1b.scatter_points.y_actual,
                marker: { color: '#64748b', size: 4, opacity: 0.45 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Degree 2',
                x: a1b.curves.x,
                y: a1b.curves.degree_2,
                line: { color: '#06b6d4', width: 2.5 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Degree 3',
                x: a1b.curves.x,
                y: a1b.curves.degree_3,
                line: { color: '#f59e0b', width: 2.5 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Degree 4',
                x: a1b.curves.x,
                y: a1b.curves.degree_4,
                line: { color: '#a855f7', width: 2.5, dash: 'dash' },
              },
            ]}
            layout={{
              title: { text: '1B: Fitted Polynomial Curves (Degrees 2, 3, 4)', font: { size: 14 } },
              xaxis: { title: a1b.feature },
              yaxis: { title: a1b.target },
            }}
          />

          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'bar',
                name: 'Train R²',
                x: a1b.comparison.map((r: any) => `Degree ${r.degree}`),
                y: a1b.comparison.map((r: any) => r.train_r2),
                marker: { color: '#06b6d4' },
              },
              {
                type: 'bar',
                name: 'Test R²',
                x: a1b.comparison.map((r: any) => `Degree ${r.degree}`),
                y: a1b.comparison.map((r: any) => r.test_r2),
                marker: { color: '#10b981' },
              },
            ]}
            layout={{
              title: { text: '1B: Training vs Testing R² Comparison', font: { size: 14 } },
              barmode: 'group',
              yaxis: { title: 'R² Score' },
            }}
          />
        </div>

        <div className="table-wrap" style={{ marginTop: 12 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Degree</th>
                <th>Train R²</th>
                <th>Test R²</th>
                <th>Train MSE</th>
                <th>Test MSE</th>
                <th>Test RMSE</th>
                <th>Test MAE</th>
                <th>Train-Test R² Gap</th>
              </tr>
            </thead>
            <tbody>
              {a1b.comparison.map((r: any) => (
                <tr key={r.degree}>
                  <td><strong>Degree {r.degree} {r.degree === a1b.best_degree ? '★' : ''}</strong></td>
                  <td>{r.train_r2.toFixed(4)}</td>
                  <td><strong>{r.test_r2.toFixed(4)}</strong></td>
                  <td>{r.train_mse}</td>
                  <td>{r.test_mse}</td>
                  <td>{r.test_rmse}</td>
                  <td>{r.test_mae}</td>
                  <td>{r.generalization_gap_r2}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Assignment 5B */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 5B — Support Vector Regression (Linear, Poly, RBF)</h2>
            <p className="card-sub">
              Multi-feature SVR across {a5b.n_features} pollutants · Best: {a5b.best_config.kernel.toUpperCase()} (C={a5b.best_config.C}, γ={a5b.best_config.gamma})
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a5b.preprocessing}</div>

        <div className="metric-chip-row">
          <div className="metric-chip"><span>Best Kernel</span><strong>{a5b.best_config.kernel.toUpperCase()}</strong></div>
          <div className="metric-chip"><span>Test R²</span><strong>{a5b.test_metrics.r2.toFixed(4)}</strong></div>
          <div className="metric-chip"><span>Test RMSE</span><strong>{a5b.test_metrics.rmse}</strong></div>
          <div className="metric-chip"><span>Test MAE</span><strong>{a5b.test_metrics.mae}</strong></div>
          <div className="metric-chip"><span>Final Fit Time</span><strong>{a5b.final_training_time_sec}s</strong></div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'markers',
                name: 'Predictions',
                x: a5b.actual_vs_predicted.actual,
                y: a5b.actual_vs_predicted.predicted,
                marker: { color: '#10b981', size: 5, opacity: 0.6 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Ideal y = x',
                x: [Math.min(...a5b.actual_vs_predicted.actual), Math.max(...a5b.actual_vs_predicted.actual)],
                y: [Math.min(...a5b.actual_vs_predicted.actual), Math.max(...a5b.actual_vs_predicted.actual)],
                line: { color: '#f59e0b', dash: 'dash', width: 2 },
              },
            ]}
            layout={{
              title: { text: `5B: SVR Actual vs Predicted (${a5b.target})`, font: { size: 14 } },
              xaxis: { title: `Actual ${a5b.target}` },
              yaxis: { title: `Predicted ${a5b.target}` },
            }}
          />

          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'markers',
                name: 'Residuals',
                x: a5b.actual_vs_predicted.predicted,
                y: a5b.actual_vs_predicted.residuals,
                marker: { color: '#a855f7', size: 5, opacity: 0.6 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Zero Error',
                x: [Math.min(...a5b.actual_vs_predicted.predicted), Math.max(...a5b.actual_vs_predicted.predicted)],
                y: [0, 0],
                line: { color: '#ef4444', dash: 'dot', width: 2 },
              },
            ]}
            layout={{
              title: { text: '5B: SVR Residual Plot', font: { size: 14 } },
              xaxis: { title: 'Predicted Value' },
              yaxis: { title: 'Residual (Actual - Predicted)' },
            }}
          />
        </div>

        <div className="table-wrap" style={{ marginTop: 12 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Kernel</th>
                <th>C</th>
                <th>Gamma</th>
                <th>Validation R²</th>
                <th>Validation RMSE</th>
                <th>Validation MAE</th>
                <th>Training Time (s)</th>
              </tr>
            </thead>
            <tbody>
              {a5b.grid_results.map((r: any, idx: number) => (
                <tr key={idx}>
                  <td><strong>{r.kernel.toUpperCase()}</strong></td>
                  <td>{r.C}</td>
                  <td>{r.gamma}</td>
                  <td><strong>{r.val_r2.toFixed(4)}</strong></td>
                  <td>{r.val_rmse}</td>
                  <td>{r.val_mae}</td>
                  <td>{r.training_time_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
