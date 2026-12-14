import React, { useMemo } from 'react';
import type { DailySummary, DecodedDailyRow, FilterState, LeaderboardData, ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';

interface OverviewTabProps {
  summary: DailySummary | null;
  filteredRows: DecodedDailyRow[] | null;
  filters: FilterState;
  leaderboard: LeaderboardData | null;
  theme: ThemeType;
}

const CAT_COLORS: Record<string, string> = {
  Good: '#10b981',
  Satisfactory: '#84cc16',
  Moderate: '#f59e0b',
  Poor: '#f97316',
  'Very Poor': '#ef4444',
  Severe: '#991b1b',
};

const BUCKET_ORDER = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe'];

export const OverviewTab: React.FC<OverviewTabProps> = ({ summary, filteredRows, filters, leaderboard, theme }) => {
  const computed = useMemo(() => {
    if (!summary) return null;

    if (!filteredRows || filteredRows.length === 0) {
      return {
        cats: summary.category_distribution,
        cities: summary.cities_geo,
        series: [] as { date: string; aqi: number; pm25: number | null; pm10: number | null }[],
      };
    }

    // Aggregate daily time series by Month (YYYY-MM) if span > 180 days, else Date
    const bucketMap = new Map<string, number>();
    BUCKET_ORDER.forEach((b) => bucketMap.set(b, 0));

    const cityAgg = new Map<string, { sumAqi: number; sumPm25: number; nPm25: number; n: number }>();
    const dateAgg = new Map<string, { sumAqi: number; sumPm25: number; nPm25: number; sumPm10: number; nPm10: number; n: number }>();

    const useMonthly = filteredRows.length > 365;

    for (const r of filteredRows) {
      bucketMap.set(r.AQI_Bucket, (bucketMap.get(r.AQI_Bucket) || 0) + 1);

      const c = cityAgg.get(r.city) || { sumAqi: 0, sumPm25: 0, nPm25: 0, n: 0 };
      c.sumAqi += r.AQI;
      if (r['PM2.5'] !== null) {
        c.sumPm25 += r['PM2.5'];
        c.nPm25 += 1;
      }
      c.n += 1;
      cityAgg.set(r.city, c);

      const dKey = useMonthly ? r.date.slice(0, 7) : r.date;
      const d = dateAgg.get(dKey) || { sumAqi: 0, sumPm25: 0, nPm25: 0, sumPm10: 0, nPm10: 0, n: 0 };
      d.sumAqi += r.AQI;
      if (r['PM2.5'] !== null) {
        d.sumPm25 += r['PM2.5'];
        d.nPm25 += 1;
      }
      if (r.PM10 !== null) {
        d.sumPm10 += r.PM10;
        d.nPm10 += 1;
      }
      d.n += 1;
      dateAgg.set(dKey, d);
    }

    const cats = BUCKET_ORDER.map((b) => ({ category: b, count: bucketMap.get(b) || 0 }));

    const geoLookup = new Map(summary.cities_geo.map((g) => [g.city, g]));
    const cities = Array.from(cityAgg.entries())
      .map(([city, v]) => {
        const base = geoLookup.get(city);
        return {
          city,
          state: base?.state || 'India',
          latitude: base?.latitude || 22.5,
          longitude: base?.longitude || 78.9,
          avg_aqi: Number((v.sumAqi / v.n).toFixed(2)),
          avg_pm25: v.nPm25 > 0 ? Number((v.sumPm25 / v.nPm25).toFixed(2)) : 0,
          records: v.n,
          category: base?.category || 'Moderate',
        };
      })
      .sort((a, b) => b.avg_aqi - a.avg_aqi);

    const series = Array.from(dateAgg.entries())
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([date, v]) => ({
        date,
        aqi: Number((v.sumAqi / v.n).toFixed(2)),
        pm25: v.nPm25 > 0 ? Number((v.sumPm25 / v.nPm25).toFixed(2)) : null,
        pm10: v.nPm10 > 0 ? Number((v.sumPm10 / v.nPm10).toFixed(2)) : null,
      }));

    return { cats, cities, series };
  }, [summary, filteredRows]);

  if (!summary || !computed) {
    return <div className="loading-box">Loading CPCB daily air-quality intelligence...</div>;
  }

  return (
    <div className="section-stack">
      <div className="pipeline-banner">
        <strong>Dataset & Preprocessing ({summary.mode.toUpperCase()} MODE):</strong> {summary.dataset_source} ·{' '}
        {summary.preprocessing_pipeline?.date_parsing} · {summary.preprocessing_pipeline?.leakage_prevention}
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">AQI, PM2.5 & PM10 Trajectory Over Time</h2>
              <p className="card-sub">
                {filters.city === 'all' ? 'All 26 Indian Cities' : filters.city} · Focus: {filters.pollutant}
              </p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Mean AQI',
                x: computed.series.map((d) => d.date),
                y: computed.series.map((d) => d.aqi),
                line: { color: '#f59e0b', width: 2.4 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'PM2.5 (µg/m³)',
                x: computed.series.map((d) => d.date),
                y: computed.series.map((d) => d.pm25),
                line: { color: '#06b6d4', width: 2 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'PM10 (µg/m³)',
                x: computed.series.map((d) => d.date),
                y: computed.series.map((d) => d.pm10),
                line: { color: '#a855f7', width: 1.8, dash: 'dot' },
              },
            ]}
            layout={{
              xaxis: { title: 'Date' },
              yaxis: { title: 'Daily Mean Concentration / AQI' },
            }}
          />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">CPCB NAQI Bucket Distribution</h2>
              <p className="card-sub">Daily observations across the 6 Indian AQI_Bucket categories</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'bar',
                x: computed.cats.map((c) => c.category),
                y: computed.cats.map((c) => c.count),
                marker: { color: computed.cats.map((c) => CAT_COLORS[c.category] || '#06b6d4') },
                text: computed.cats.map((c) => c.count.toLocaleString()),
                textposition: 'outside',
              },
            ]}
            layout={{
              xaxis: { title: 'AQI_Bucket' },
              yaxis: { title: 'Daily Observations' },
            }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">City-Wise Mean AQI & PM2.5 Comparison</h2>
              <p className="card-sub">Ranked across {computed.cities.length} Indian cities</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={370}
            data={[
              {
                type: 'bar',
                name: 'Mean AQI',
                x: computed.cities.map((c) => c.city),
                y: computed.cities.map((c) => c.avg_aqi),
                marker: { color: '#06b6d4' },
              },
              {
                type: 'bar',
                name: 'Mean PM2.5 (µg/m³)',
                x: computed.cities.map((c) => c.city),
                y: computed.cities.map((c) => c.avg_pm25),
                marker: { color: '#f59e0b' },
              },
            ]}
            layout={{
              barmode: 'group',
              xaxis: { title: 'City', tickangle: -30 },
              yaxis: { title: 'Value' },
            }}
          />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">India City Air-Quality Geo-Map</h2>
              <p className="card-sub">Indian cities sized & colored by Mean Daily AQI</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={370}
            data={[
              {
                type: 'scattergeo',
                mode: 'markers+text',
                lat: computed.cities.map((s) => s.latitude),
                lon: computed.cities.map((s) => s.longitude),
                text: computed.cities.map((s) => s.city),
                textposition: 'top center',
                textfont: { size: 9 },
                customdata: computed.cities.map((s) => [s.city, s.state, s.avg_aqi, s.avg_pm25, s.records]),
                hovertemplate:
                  '<b>%{customdata[0]}</b> (%{customdata[1]})<br>Mean AQI: %{customdata[2]}<br>Mean PM2.5: %{customdata[3]} µg/m³<br>Days: %{customdata[4]}<extra></extra>',
                marker: {
                  size: computed.cities.map((s) => Math.max(9, Math.min(24, s.avg_aqi / 12))),
                  color: computed.cities.map((s) => s.avg_aqi),
                  colorscale: 'YlOrRd',
                  showscale: true,
                  colorbar: { title: 'Mean AQI', thickness: 12 },
                  line: { width: 1, color: '#ffffff' },
                },
              },
            ]}
            layout={{
              margin: { t: 10, r: 10, b: 10, l: 10 },
              geo: {
                scope: 'asia',
                center: { lat: 21.8, lon: 79.0 },
                projection: { scale: 3.3 },
                showland: true,
                landcolor: theme === 'dark' ? '#131f35' : '#e2e8f0',
                showcountries: true,
                countrycolor: theme === 'dark' ? '#334155' : '#94a3b8',
                showcoastlines: true,
                coastlinecolor: theme === 'dark' ? '#475569' : '#64748b',
                bgcolor: 'rgba(0,0,0,0)',
              },
            }}
          />
        </div>
      </div>

      {leaderboard && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">12-Assignment ML Execution Leaderboard ({leaderboard.mode.toUpperCase()} Mode)</h2>
              <p className="card-sub">Metrics precomputed offline from city_day.csv using scikit-learn & NumPy</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Assignment</th>
                  <th>Classification Model</th>
                  <th>Accuracy</th>
                  <th>Balanced Acc</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>Weighted F1</th>
                  <th>ROC-AUC</th>
                </tr>
              </thead>
              <tbody>
                {leaderboard.classification_leaderboard.map((row) => (
                  <tr key={row.assignment + row.model}>
                    <td><strong>#{row.rank}</strong></td>
                    <td>{row.assignment}</td>
                    <td><strong>{row.model}</strong></td>
                    <td>{(row.accuracy * 100).toFixed(2)}%</td>
                    <td>{(row.balanced_accuracy * 100).toFixed(2)}%</td>
                    <td>{row.precision.toFixed(4)}</td>
                    <td>{row.recall.toFixed(4)}</td>
                    <td><strong>{row.f1_score.toFixed(4)}</strong></td>
                    <td>{row.roc_auc !== null ? row.roc_auc.toFixed(4) : 'N/A'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
