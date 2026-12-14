import React from 'react';
import type { ThemeType } from '../../types/dashboard';
import { PlotlyChart } from '../PlotlyChart';

interface KmeansClusteringTabProps {
  data: any;
  theme: ThemeType;
}

export const KmeansClusteringTab: React.FC<KmeansClusteringTabProps> = ({ data, theme }) => {
  if (!data) {
    return <div className="loading-box">Loading Assignments 4A (From Scratch) & 4B (Elbow Method)...</div>;
  }

  const a4a = data.assignment_4a;
  const a4b = data.assignment_4b;

  const buildClusterTraces = (sc: any) => {
    const clusterIds: number[] = Array.from(new Set(sc.cluster)).sort((a: any, b: any) => a - b) as number[];
    const traces: any[] = clusterIds.map((cid) => {
      const idxs = sc.cluster.map((v: number, i: number) => (v === cid ? i : -1)).filter((i: number) => i >= 0);
      return {
        type: 'scatter',
        mode: 'markers',
        name: `Cluster ${cid}`,
        x: idxs.map((i: number) => sc.x[i]),
        y: idxs.map((i: number) => sc.y[i]),
        text: idxs.map((i: number) => `${sc.city[i]} · ${sc.aqi_category[i]}`),
        marker: { size: 6, opacity: 0.6 },
      };
    });
    traces.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Centroids',
      x: sc.centroids_x,
      y: sc.centroids_y,
      marker: { size: 16, symbol: 'x', color: '#f43f5e', line: { width: 2, color: '#ffffff' } },
    });
    return traces;
  };

  return (
    <div className="section-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 4A — K-Means From Scratch (Pure NumPy, K={a4a.k})</h2>
            <p className="card-sub">
              Converged: {a4a.converged ? 'Yes' : 'Max Iter'} in {a4a.iteration_count} iterations · Manual WCSS (scaled) = {a4a.wcss_scaled}
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a4a.preprocessing}</div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={buildClusterTraces(a4a.scatter)}
            layout={{
              title: { text: `4A: Manual K-Means Clusters (${a4a.features[0]} vs ${a4a.features[1]})`, font: { size: 14 } },
              xaxis: { title: a4a.features[0] },
              yaxis: { title: a4a.features[1] },
            }}
          />

          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Centroid Movement (L2)',
                x: a4a.iteration_history.map((h: any) => h.iteration),
                y: a4a.iteration_history.map((h: any) => h.centroid_movement),
                line: { color: '#06b6d4', width: 2.5 },
              },
            ]}
            layout={{
              title: { text: '4A: Centroid Update Convergence Trajectory', font: { size: 14 } },
              xaxis: { title: 'Iteration' },
              yaxis: { title: 'Centroid Movement Norm' },
            }}
          />
        </div>

        <div className="grid-2" style={{ marginTop: 12 }}>
          <div className="card" style={{ background: 'var(--bg-elevated)' }}>
            <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>Initial vs Final Centroids ({a4a.features.join(', ')})</h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Cluster</th>
                    <th>Initial Centroid</th>
                    <th>Final Centroid</th>
                    <th>Size</th>
                  </tr>
                </thead>
                <tbody>
                  {a4a.cluster_sizes.map((cs: any, idx: number) => (
                    <tr key={cs.cluster_id}>
                      <td><strong>{cs.cluster}</strong></td>
                      <td>[{a4a.initial_centroids[idx]?.join(', ')}]</td>
                      <td><strong>[{a4a.final_centroids[idx]?.join(', ')}]</strong></td>
                      <td>{cs.size.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card" style={{ background: 'var(--bg-elevated)' }}>
            <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>Cluster Pollution Profile</h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Cluster</th>
                    <th>Size</th>
                    <th>Mean PM2.5</th>
                    <th>Mean PM10</th>
                    <th>Mean NO2</th>
                    <th>Mean AQI</th>
                    <th>Dominant Bucket</th>
                  </tr>
                </thead>
                <tbody>
                  {a4a.pollution_profile.map((p: any) => (
                    <tr key={p.cluster}>
                      <td><strong>{p.cluster}</strong></td>
                      <td>{p.size.toLocaleString()}</td>
                      <td>{p['PM2.5']}</td>
                      <td>{p.PM10}</td>
                      <td>{p.NO2}</td>
                      <td><strong>{p.AQI}</strong></td>
                      <td>{p.dominant_category}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Assignment 4B — K-Means With Elbow Method (Optimal K={a4b.selected_optimal_k})</h2>
            <p className="card-sub">
              Silhouette Score = {a4b.silhouette_score} · {a4b.comparison_with_scratch.summary}
            </p>
          </div>
        </div>
        <div className="pipeline-banner" style={{ marginBottom: 12 }}>{a4b.preprocessing}</div>

        <div className="grid-2">
          <PlotlyChart
            theme={theme}
            height={360}
            data={[
              {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'WCSS / Inertia',
                x: a4b.elbow_curve.map((e: any) => e.k),
                y: a4b.elbow_curve.map((e: any) => e.wcss),
                line: { color: '#f59e0b', width: 2.8 },
                marker: { size: 8 },
              },
            ]}
            layout={{
              title: { text: `4B: Elbow Method (K=1..10, Selected Optimal K=${a4b.selected_optimal_k})`, font: { size: 14 } },
              xaxis: { title: 'Number of Clusters (K)', dtick: 1 },
              yaxis: { title: 'WCSS (Inertia)' },
              shapes: [
                {
                  type: 'line',
                  x0: a4b.selected_optimal_k,
                  x1: a4b.selected_optimal_k,
                  y0: 0,
                  y1: 1,
                  yref: 'paper',
                  line: { color: '#10b981', width: 2, dash: 'dot' },
                },
              ],
            }}
          />

          <PlotlyChart
            theme={theme}
            height={360}
            data={buildClusterTraces(a4b.scatter)}
            layout={{
              title: { text: `4B: Optimal K=${a4b.selected_optimal_k} Cluster Scatter`, font: { size: 14 } },
              xaxis: { title: a4b.features[0] },
              yaxis: { title: a4b.features[1] },
            }}
          />
        </div>

        <div className="grid-2" style={{ marginTop: 12 }}>
          <PlotlyChart
            theme={theme}
            height={320}
            data={[
              {
                type: 'bar',
                name: 'Cluster Size',
                x: a4b.cluster_sizes.map((c: any) => c.cluster),
                y: a4b.cluster_sizes.map((c: any) => c.size),
                marker: { color: '#06b6d4' },
                text: a4b.cluster_sizes.map((c: any) => c.size.toLocaleString()),
                textposition: 'outside',
              },
            ]}
            layout={{
              title: { text: '4B: Cluster Size Distribution', font: { size: 14 } },
              yaxis: { title: 'Daily Observations' },
            }}
          />

          <div className="card" style={{ background: 'var(--bg-elevated)' }}>
            <h3 style={{ margin: '0 0 8px', fontSize: '0.94rem' }}>City Distribution Across Clusters (4A)</h3>
            <div className="table-wrap" style={{ maxHeight: 270 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    {Object.keys(a4a.city_distribution[0] || {}).map((k) => <th key={k}>{k}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {a4a.city_distribution.map((row: any, idx: number) => (
                    <tr key={idx}>
                      {Object.keys(row).map((k) => <td key={k}>{row[k]}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
