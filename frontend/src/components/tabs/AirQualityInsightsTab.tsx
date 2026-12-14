import React, { useState } from 'react';
import { Sparkles } from 'lucide-react';
import { predictWithVercelOrWeights } from '../../api/client';
import type { DailySummary, DecodedDailyRow, ModeType, ThemeType } from '../../types/dashboard';
import { aqiBadgeClass } from '../KpiGrid';
import { PlotlyChart } from '../PlotlyChart';

interface AirQualityInsightsTabProps {
  summary: DailySummary | null;
  filteredRows: DecodedDailyRow[] | null;
  mode: ModeType;
  theme: ThemeType;
}

export const AirQualityInsightsTab: React.FC<AirQualityInsightsTabProps> = ({ summary, filteredRows, mode, theme }) => {
  const [pm25, setPm25] = useState<number>(88);
  const [pm10, setPm10] = useState<number>(155);
  const [no2, setNo2] = useState<number>(42);
  const [co, setCo] = useState<number>(1.2);
  const [so2, setSo2] = useState<number>(14);
  const [o3, setO3] = useState<number>(38);
  const [nh3, setNh3] = useState<number>(26);
  const [benzene, setBenzene] = useState<number>(2.5);
  const [toluene, setToluene] = useState<number>(8.4);
  const [xylene, setXylene] = useState<number>(2.1);

  const [predResult, setPredResult] = useState<any>(null);
  const [predLoading, setPredLoading] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);

  if (!summary) {
    return <div className="loading-box">Loading Indian air-quality insights...</div>;
  }

  // Compute seasonal / monthly profile from filteredRows (or fallback summary)
  const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const monthBuckets = Array.from({ length: 12 }, (_, idx) => ({ month: monthNames[idx], sumAqi: 0, sumPm25: 0, nPm25: 0, n: 0 }));
  (filteredRows || []).forEach((r) => {
    const mIdx = Number(r.date.slice(5, 7)) - 1;
    if (mIdx >= 0 && mIdx < 12) {
      monthBuckets[mIdx].sumAqi += r.AQI;
      monthBuckets[mIdx].n += 1;
      if (r['PM2.5'] !== null) {
        monthBuckets[mIdx].sumPm25 += r['PM2.5'];
        monthBuckets[mIdx].nPm25 += 1;
      }
    }
  });
  const seasonal = monthBuckets.map((b) => ({
    month: b.month,
    aqi: b.n > 0 ? Number((b.sumAqi / b.n).toFixed(1)) : 0,
    pm25: b.nPm25 > 0 ? Number((b.sumPm25 / b.nPm25).toFixed(1)) : 0,
  }));

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setPredLoading(true);
    setPredError(null);
    try {
      const res = await predictWithVercelOrWeights({
        mode,
        'PM2.5': pm25,
        PM10: pm10,
        NO2: no2,
        CO: co,
        SO2: so2,
        O3: o3,
        NH3: nh3,
        Benzene: benzene,
        Toluene: toluene,
        Xylene: xylene,
      });
      setPredResult(res);
    } catch (err: any) {
      setPredError(err?.message || 'Prediction failed');
    } finally {
      setPredLoading(false);
    }
  };

  return (
    <div className="section-stack">
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Monthly Seasonal Air-Quality Pattern (2015–2020)</h2>
              <p className="card-sub">Monsoon clean-air dip (Jul–Sep) vs winter inversion peak (Nov–Jan)</p>
            </div>
          </div>
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Mean AQI',
                x: seasonal.map((s) => s.month),
                y: seasonal.map((s) => s.aqi),
                line: { color: '#f59e0b', width: 2.5 },
              },
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Mean PM2.5 (µg/m³)',
                x: seasonal.map((s) => s.month),
                y: seasonal.map((s) => s.pm25),
                line: { color: '#06b6d4', width: 2.3 },
              },
            ]}
            layout={{
              xaxis: { title: 'Month' },
              yaxis: { title: 'Concentration / Index' },
            }}
          />
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live AQI & Category Predictor (Vercel Serverless / Precomputed Weights)</h2>
              <p className="card-sub">Predicts Daily AQI & AQI_Bucket from pollutant readings using trained city_day.csv models</p>
            </div>
          </div>

          <form onSubmit={handlePredict}>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(125px, 1fr))', gap: 8 }}>
              <div className="field-group"><label>PM2.5</label><input type="number" step="0.1" className="input" value={pm25} onChange={(e) => setPm25(Number(e.target.value))} /></div>
              <div className="field-group"><label>PM10</label><input type="number" step="0.1" className="input" value={pm10} onChange={(e) => setPm10(Number(e.target.value))} /></div>
              <div className="field-group"><label>NO2</label><input type="number" step="0.1" className="input" value={no2} onChange={(e) => setNo2(Number(e.target.value))} /></div>
              <div className="field-group"><label>CO</label><input type="number" step="0.1" className="input" value={co} onChange={(e) => setCo(Number(e.target.value))} /></div>
              <div className="field-group"><label>SO2</label><input type="number" step="0.1" className="input" value={so2} onChange={(e) => setSo2(Number(e.target.value))} /></div>
              <div className="field-group"><label>O3</label><input type="number" step="0.1" className="input" value={o3} onChange={(e) => setO3(Number(e.target.value))} /></div>
              <div className="field-group"><label>NH3</label><input type="number" step="0.1" className="input" value={nh3} onChange={(e) => setNh3(Number(e.target.value))} /></div>
              <div className="field-group"><label>Benzene</label><input type="number" step="0.1" className="input" value={benzene} onChange={(e) => setBenzene(Number(e.target.value))} /></div>
              <div className="field-group"><label>Toluene</label><input type="number" step="0.1" className="input" value={toluene} onChange={(e) => setToluene(Number(e.target.value))} /></div>
              <div className="field-group"><label>Xylene</label><input type="number" step="0.1" className="input" value={xylene} onChange={(e) => setXylene(Number(e.target.value))} /></div>
            </div>

            <div style={{ marginTop: 12 }}>
              <button type="submit" className="btn btn-primary" disabled={predLoading}>
                <Sparkles size={14} />
                {predLoading ? 'Predicting...' : 'Predict AQI & Category'}
              </button>
            </div>
          </form>

          {predError && <div className="alert-box" style={{ marginTop: 10 }}>{predError}</div>}

          {predResult && (
            <div className="card" style={{ marginTop: 12, background: 'var(--bg-elevated)' }}>
              <div style={{ fontSize: '0.84rem', lineHeight: 1.7 }}>
                <div>
                  <strong>Predicted Daily AQI (Multi-Feature Linear Regression):</strong>{' '}
                  <strong style={{ fontSize: '1.05rem', color: 'var(--accent-primary)' }}>{predResult.predicted_aqi}</strong>
                </div>
                <div style={{ marginTop: 4 }}>
                  <strong>Tuned Decision Tree (6B) Bucket:</strong>{' '}
                  <span className={aqiBadgeClass(predResult.classification_predictions.decision_tree_tuned.predicted_category)}>
                    {predResult.classification_predictions.decision_tree_tuned.predicted_category}
                  </span>{' '}
                  · <strong>LogReg (2A) Bucket:</strong>{' '}
                  <span className={aqiBadgeClass(predResult.classification_predictions.logistic_regression_2a.predicted_category)}>
                    {predResult.classification_predictions.logistic_regression_2a.predicted_category}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Indian City Air Quality Summary ({summary.cities_geo.length} Cities)</h2>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>City</th>
                <th>State</th>
                <th>Latitude</th>
                <th>Longitude</th>
                <th>Mean AQI</th>
                <th>Max AQI</th>
                <th>Mean PM2.5</th>
                <th>Mean PM10</th>
                <th>Daily Records</th>
                <th>Dominant Bucket</th>
              </tr>
            </thead>
            <tbody>
              {summary.cities_geo.map((s) => (
                <tr key={s.city}>
                  <td><strong>{s.city}</strong></td>
                  <td>{s.state}</td>
                  <td>{s.latitude}</td>
                  <td>{s.longitude}</td>
                  <td><strong>{s.avg_aqi}</strong></td>
                  <td>{s.max_aqi}</td>
                  <td>{s.avg_pm25}</td>
                  <td>{s.avg_pm10}</td>
                  <td>{s.records.toLocaleString()}</td>
                  <td><span className={aqiBadgeClass(s.category)}>{s.category}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
