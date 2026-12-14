import React from 'react';
import type { DailySummary, DecodedDailyRow, ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';
import { aqiBadgeClass } from '../KpiGrid';

interface DatasetExplorerTabProps {
  summary: DailySummary | null;
  filteredRows: DecodedDailyRow[] | null;
  pageOffset: number;
  pageLimit: number;
  onPageChange: (newOffset: number) => void;
  theme: ThemeType;
}

export const DatasetExplorerTab: React.FC<DatasetExplorerTabProps> = ({
  summary,
  filteredRows,
  pageOffset,
  pageLimit,
  onPageChange,
  theme,
}) => {
  if (!summary) {
    return <div className="loading-box">Loading dataset explorer...</div>;
  }

  const corr = summary.correlation_matrix;
  const rows = filteredRows || [];
  const total = rows.length;
  // Show newest first
  const pageSlice = rows.slice().reverse().slice(pageOffset, pageOffset + pageLimit);
  const canPrev = pageOffset > 0;
  const canNext = pageOffset + pageLimit < total;

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Pollutant & AQI Pearson Correlation Heatmap (city_day.csv)</h2>
            <p className="card-sub">Correlation across daily pollutants & CPCB AQI ({summary.mode.toUpperCase()} mode)</p>
          </div>
        </div>
        <PlotlyChart
          theme={theme}
          height={460}
          data={[
            {
              type: 'heatmap',
              z: corr.values,
              x: corr.columns,
              y: corr.columns,
              colorscale: 'RdBu',
              zmin: -1,
              zmax: 1,
              reversescale: true,
              text: corr.values.map((row) => row.map((v) => v.toFixed(2))),
              texttemplate: '%{text}',
              textfont: { size: 10 },
            },
          ]}
          layout={{
            margin: { t: 20, r: 20, b: 80, l: 90 },
            xaxis: { tickangle: -30 },
            yaxis: { autorange: 'reversed' },
          }}
        />
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Dataset Statistical Summary (Before Train-Only Imputation)</h2>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Valid Count</th>
                <th>Mean</th>
                <th>Std Dev</th>
                <th>Min</th>
                <th>Median</th>
                <th>Max</th>
                <th>Missing</th>
              </tr>
            </thead>
            <tbody>
              {summary.summary_stats.map((s) => (
                <tr key={s.column}>
                  <td><strong>{s.column}</strong></td>
                  <td>{s.count.toLocaleString()}</td>
                  <td>{s.mean}</td>
                  <td>{s.std}</td>
                  <td>{s.min}</td>
                  <td>{s.median}</td>
                  <td>{s.max}</td>
                  <td>{s.missing_count.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Daily Records Explorer ({total.toLocaleString()} matching rows)</h2>
            <p className="card-sub">
              Showing {total === 0 ? 0 : pageOffset + 1}–{Math.min(pageOffset + pageLimit, total)} (paginated client-side from city_day.csv)
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn" disabled={!canPrev} onClick={() => onPageChange(Math.max(0, pageOffset - pageLimit))}>
              Previous
            </button>
            <button type="button" className="btn" disabled={!canNext} onClick={() => onPageChange(pageOffset + pageLimit)}>
              Next
            </button>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>City</th>
                <th>Date</th>
                <th>PM2.5</th>
                <th>PM10</th>
                <th>NO2</th>
                <th>CO</th>
                <th>SO2</th>
                <th>O3</th>
                <th>AQI</th>
                <th>AQI_Bucket</th>
              </tr>
            </thead>
            <tbody>
              {pageSlice.map((r, idx) => (
                <tr key={`${r.city}-${r.date}-${idx}`}>
                  <td><strong>{r.city}</strong></td>
                  <td>{r.date}</td>
                  <td>{r['PM2.5'] ?? '—'}</td>
                  <td>{r.PM10 ?? '—'}</td>
                  <td>{r.NO2 ?? '—'}</td>
                  <td>{r.CO ?? '—'}</td>
                  <td>{r.SO2 ?? '—'}</td>
                  <td>{r.O3 ?? '—'}</td>
                  <td><strong>{r.AQI}</strong></td>
                  <td><span className={aqiBadgeClass(r.AQI_Bucket)}>{r.AQI_Bucket}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
