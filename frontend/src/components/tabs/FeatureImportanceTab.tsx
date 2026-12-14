import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';

interface FeatureImportanceTabProps {
  data: any;
  theme: ThemeType;
}

export const FeatureImportanceTab: React.FC<FeatureImportanceTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Loading feature importance rankings...</div>;
  }

  const dtTop = (data.decision_tree_importance || []).slice().reverse();
  const lrTop = (data.logistic_regression_importance || []).slice().reverse();
  const corrs = (data.target_correlations || []).slice().reverse();

  return (
    <div className="section-stack">
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Decision Tree Feature Importance (6B Tuned)</h2>
              <p className="card-sub">Normalized Gini / Entropy impurity reduction across the 10 pollutant predictors</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={420}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: dtTop.map((r: any) => r.importance),
                y: dtTop.map((r: any) => r.feature),
                marker: { color: '#10b981' },
                text: dtTop.map((r: any) => r.importance.toFixed(4)),
                textposition: 'outside',
              },
            ]}
            layout={{ margin: { t: 20, r: 60, b: 40, l: 110 }, xaxis: { title: 'Importance' } }}
          />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Logistic Regression Standardized Coefficient Importance (2A)</h2>
              <p className="card-sub">Mean absolute standardized weight across NAQI buckets</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={420}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                x: lrTop.map((r: any) => r.importance),
                y: lrTop.map((r: any) => r.feature),
                marker: { color: '#06b6d4' },
                text: lrTop.map((r: any) => r.importance.toFixed(4)),
                textposition: 'outside',
              },
            ]}
            layout={{ margin: { t: 20, r: 60, b: 40, l: 110 }, xaxis: { title: 'Normalized |Coef|' } }}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Correlation with Daily AQI & PM2.5</h2>
            <p className="card-sub">Pearson correlation between pollutant predictors and target AQI / PM2.5</p>
          </div>
        </div>
        <PlotlyChart
          theme={theme}
          height={400}
          data={[
            {
              type: 'bar',
              orientation: 'h',
              name: 'Corr with AQI',
              x: corrs.map((r: any) => r.corr_aqi),
              y: corrs.map((r: any) => r.feature),
              marker: { color: '#f59e0b' },
            },
            {
              type: 'bar',
              orientation: 'h',
              name: 'Corr with PM2.5',
              x: corrs.map((r: any) => r.corr_pm25),
              y: corrs.map((r: any) => r.feature),
              marker: { color: '#a855f7' },
            },
          ]}
          layout={{
            barmode: 'group',
            margin: { t: 20, r: 30, b: 40, l: 110 },
            xaxis: { title: 'Pearson Correlation (r)' },
          }}
        />
      </div>
    </div>
  );
};
