import React from 'react';
import type { DailySummary, LeaderboardData, ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';

interface CrossValidationTabProps {
  leaderboard: LeaderboardData | null;
  summary: DailySummary | null;
  regressionData: any;
  theme: ThemeType;
}

export const CrossValidationTab: React.FC<CrossValidationTabProps> = ({
  leaderboard,
  summary,
  regressionData,
  theme,
}) => {
  if (!leaderboard || !summary) {
    return <div className="loading-box">Loading 5-fold cross-validation profiles...</div>;
  }

  const cvModels = leaderboard.classification_leaderboard.filter((m) => Array.isArray(m.cv_f1_scores));
  const folds = ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5'];
  const defaultReg = regressionData?.variants?.[regressionData?.default_key];

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">5-Fold Stratified Cross-Validation Stability (Classification)</h2>
            <p className="card-sub">StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on training split only</p>
          </div>
        </div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={380}
            data={[
              {
                type: 'bar',
                x: cvModels.map((m) => `${m.assignment}: ${m.model.split('(')[0].trim()}`),
                y: cvModels.map((m) => m.cv_f1_mean),
                marker: { color: '#06b6d4' },
                text: cvModels.map((m) => (m.cv_f1_mean || 0).toFixed(4)),
                textposition: 'outside',
              },
            ]}
            layout={{
              title: { text: 'Mean 5-Fold CV Weighted F1-Score', font: { size: 14 } },
              yaxis: { title: 'Mean CV F1', range: [0, 1.08] },
              xaxis: { tickangle: -20 },
            }}
          />

          <PlotlyChart
            theme={theme}
            height={380}
            data={cvModels.map((m) => ({
              type: 'scatter',
              mode: 'lines+markers',
              name: `${m.assignment}: ${m.model.split('(')[0].trim()}`,
              x: folds,
              y: m.cv_f1_scores,
            }))}
            layout={{
              title: { text: 'Fold-by-Fold CV Weighted F1 Consistency', font: { size: 14 } },
              yaxis: { title: 'Weighted F1' },
            }}
          />
        </div>
      </div>

      {defaultReg?.assignment_1a?.cv_r2_scores && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Chronological TimeSeriesSplit 5-Fold CV (Assignment 1A Regression)</h2>
              <p className="card-sub">Respects chronological Date ordering on Train + Validation data</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={310}
            data={[
              {
                type: 'bar',
                x: folds,
                y: defaultReg.assignment_1a.cv_r2_scores,
                marker: { color: '#f59e0b' },
                text: defaultReg.assignment_1a.cv_r2_scores.map((v: number) => v.toFixed(4)),
                textposition: 'outside',
              },
            ]}
            layout={{
              yaxis: { title: 'TimeSeriesSplit R²' },
            }}
          />
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Exact Preprocessing & Target Leakage Audit</h2>
          </div>
        </div>
        <pre
          style={{
            margin: 0,
            padding: 14,
            borderRadius: 10,
            background: 'var(--bg-elevated)',
            color: 'var(--text-primary)',
            fontSize: '0.8rem',
            fontFamily: 'var(--font-mono)',
            overflowX: 'auto',
          }}
        >
          {JSON.stringify(summary.preprocessing_pipeline, null, 2)}
        </pre>
      </div>
    </div>
  );
};
