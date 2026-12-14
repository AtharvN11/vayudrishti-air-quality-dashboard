import React from 'react';
import {
  Activity,
  Building2,
  Database,
  Gauge,
  MapPin,
  Medal,
  Sparkles,
  TrendingUp,
  Wind,
  Calendar,
} from 'lucide-react';
import type { DailySummary, FilterState, LeaderboardData } from '../types/dashboard';

interface KpiGridProps {
  summary: DailySummary | null;
  filteredStats: {
    count: number;
    nCities: number;
    avgAqi: number;
    avgPm25: number;
    latestAqi: number;
    latestCategory: string;
    latestCity: string;
  } | null;
  leaderboard: LeaderboardData | null;
  filters: FilterState;
}

export function aqiBadgeClass(cat: string): string {
  const norm = (cat || '').toLowerCase().replace(/\s+/g, '');
  if (norm === 'good') return 'badge badge-good';
  if (norm === 'satisfactory') return 'badge badge-satisfactory';
  if (norm === 'moderate') return 'badge badge-moderate';
  if (norm === 'poor') return 'badge badge-poor';
  if (norm === 'verypoor') return 'badge badge-verypoor';
  return 'badge badge-severe';
}

export const KpiGrid: React.FC<KpiGridProps> = ({ summary, filteredStats, leaderboard, filters }) => {
  const count = filteredStats ? filteredStats.count : summary?.total_records;
  const nCities = filteredStats ? filteredStats.nCities : summary?.n_cities;
  const avgAqi = filteredStats ? filteredStats.avgAqi : summary?.avg_aqi;
  const avgPm25 = filteredStats ? filteredStats.avgPm25 : summary?.avg_pm25;
  const latestAqi = filteredStats ? filteredStats.latestAqi : summary?.current_aqi;
  const latestCat = filteredStats ? filteredStats.latestCategory : summary?.current_aqi_category;
  const latestCity = filteredStats ? filteredStats.latestCity : summary?.current_city;

  const selectedPlace =
    filters.city !== 'all' ? filters.city : summary ? `All India (${nCities ?? summary.n_cities} Cities)` : '—';

  const cards = [
    {
      label: 'Daily Air-Quality Records',
      value: count !== undefined ? count.toLocaleString() : '—',
      sub: summary ? `Source: city_day.csv (${summary.raw_csv_records.toLocaleString()} raw)` : 'Loading...',
      icon: <Database size={15} />,
    },
    {
      label: 'Indian Cities Covered',
      value: nCities !== undefined ? String(nCities) : '—',
      sub: summary ? `Across ${summary.n_states} States / UTs` : '',
      icon: <Building2 size={15} />,
    },
    {
      label: 'Date Span',
      value: summary ? `${summary.date_min.slice(0, 4)}–${summary.date_max.slice(0, 4)}` : '—',
      sub: summary ? `${summary.date_min} to ${summary.date_max}` : '',
      icon: <Calendar size={15} />,
    },
    {
      label: 'Monitored Pollutants',
      value: summary ? String(summary.n_pollutants) : '—',
      sub: 'PM2.5, PM10, NOx, CO, SO2, O3, BTX',
      icon: <Wind size={15} />,
    },
    {
      label: 'Best Regression Model',
      value: leaderboard ? leaderboard.best_regression_model.split('(')[0].trim() : '—',
      sub: leaderboard ? leaderboard.best_regression_model : 'Loading...',
      icon: <TrendingUp size={15} />,
    },
    {
      label: 'Best R² Score',
      value: leaderboard ? leaderboard.best_regression_r2.toFixed(4) : '—',
      sub: 'Chronological 70/15/15 test split',
      icon: <Gauge size={15} />,
    },
    {
      label: 'Best Classification Model',
      value: leaderboard ? leaderboard.best_classification_model.split('(')[0].trim() : '—',
      sub: leaderboard ? leaderboard.best_classification_model : 'Loading...',
      icon: <Medal size={15} />,
    },
    {
      label: 'Best Weighted F1-Score',
      value: leaderboard ? leaderboard.best_classification_f1.toFixed(4) : '—',
      sub: leaderboard ? `Accuracy: ${(leaderboard.best_classification_accuracy * 100).toFixed(2)}%` : '',
      icon: <Sparkles size={15} />,
    },
    {
      label: 'Selected City Filter',
      value: selectedPlace,
      sub: avgAqi !== undefined && avgPm25 !== undefined ? `Mean AQI: ${avgAqi.toFixed(1)} | PM2.5: ${avgPm25.toFixed(1)}` : '',
      icon: <MapPin size={15} />,
    },
    {
      label: 'Latest AQI Category',
      value: latestCat ? (
        <span className={aqiBadgeClass(latestCat)} style={{ fontSize: '0.95rem' }}>
          {latestCat} ({latestAqi})
        </span>
      ) : (
        '—'
      ),
      sub: latestCity ? `Latest reading: ${latestCity}` : '',
      icon: <Activity size={15} />,
    },
  ];

  return (
    <section className="kpi-grid" aria-label="Live Air Quality and ML KPIs">
      {cards.map((c) => (
        <div className="kpi-card" key={c.label}>
          <div className="kpi-label">
            <span>{c.label}</span>
            <span style={{ color: 'var(--accent-primary)' }}>{c.icon}</span>
          </div>
          <div className="kpi-value" title={typeof c.value === 'string' ? c.value : undefined}>
            {c.value}
          </div>
          <div className="kpi-sub" title={c.sub}>
            {c.sub}
          </div>
        </div>
      ))}
    </section>
  );
};
