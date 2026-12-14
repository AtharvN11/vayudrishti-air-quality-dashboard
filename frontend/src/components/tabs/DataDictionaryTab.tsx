import React, { useState } from 'react';
import { aqiBadgeClass } from '../KpiGrid';

interface DataDictionaryTabProps {
  columns: any[];
  naqiBreakpoints: any[];
}

export const DataDictionaryTab: React.FC<DataDictionaryTabProps> = ({ columns, naqiBreakpoints }) => {
  const [query, setQuery] = useState('');

  if (!columns || columns.length === 0) {
    return <div className="loading-box">Loading data dictionary...</div>;
  }

  const filteredCols = columns.filter((c) => {
    if (!query.trim()) return true;
    const q = query.toLowerCase();
    return (
      c.column.toLowerCase().includes(q) ||
      c.group.toLowerCase().includes(q) ||
      c.description.toLowerCase().includes(q)
    );
  });

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Dataset Source & Vercel-Only Architecture</h2>
            <p className="card-sub">India Air Quality Dataset — Daily City-Level Data (city_day.csv, 2015–2020)</p>
          </div>
        </div>
        <div style={{ fontSize: '0.86rem', lineHeight: 1.65, color: 'var(--text-secondary)' }}>
          <p style={{ marginTop: 0 }}>
            <strong>Kaggle Source:</strong>{' '}
            <a href="https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india" target="_blank" rel="noreferrer" style={{ color: 'var(--accent-primary)' }}>
              https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
            </a>{' '}
            (<code>city_day.csv</code> — 29,531 daily city observations across 26 Indian cities; 24,850 valid labeled records after cleaning).
          </p>
          <p style={{ marginBottom: 0 }}>
            All 12 ML assignments were precomputed offline from <code>city_day.csv</code> into lightweight JSON artifacts under <code>public/results/</code> and paired with zero-dependency Vercel serverless functions (<code>/api/summary</code>, <code>/api/metrics</code>, <code>/api/models</code>, <code>/api/predict</code>). No external Render or Python backend is required.
          </p>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Indian CPCB National Air Quality Index (NAQI) 6-Category Thresholds</h2>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>AQI_Bucket</th>
                <th>AQI Range</th>
                <th>Badge Preview</th>
              </tr>
            </thead>
            <tbody>
              {naqiBreakpoints.map((b) => (
                <tr key={b.category}>
                  <td><strong>{b.category}</strong></td>
                  <td>{b.aqi_min} – {b.category === 'Severe' ? '500+' : b.aqi_max}</td>
                  <td><span className={aqiBadgeClass(b.category)}>{b.category}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Complete Data Dictionary ({filteredCols.length} fields)</h2>
          </div>
          <input
            type="text"
            className="input"
            style={{ maxWidth: 260 }}
            placeholder="Filter columns..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Column</th>
                <th>Group</th>
                <th>Data Type</th>
                <th>Unit</th>
                <th>Description</th>
              </tr>
            </thead>
            <tbody>
              {filteredCols.map((c) => (
                <tr key={c.column}>
                  <td><code><strong>{c.column}</strong></code></td>
                  <td>{c.group}</td>
                  <td>{c.dtype}</td>
                  <td>{c.unit}</td>
                  <td style={{ whiteSpace: 'normal', minWidth: 260 }}>{c.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
