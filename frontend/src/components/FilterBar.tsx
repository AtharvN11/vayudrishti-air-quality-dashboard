import React from 'react';
import { RotateCcw } from 'lucide-react';
import type { DailySummary, FilterState } from '../types/dashboard';

interface FilterBarProps {
  filters: FilterState;
  summary: DailySummary | null;
  onChange: (patch: Partial<FilterState>) => void;
  onReset: () => void;
}

const MODEL_OPTIONS = [
  'All Models',
  '1A: Simple Linear Regression',
  '1B: Polynomial Regression',
  '2A: Logistic Regression (No PCA)',
  '2B: Logistic Regression (With PCA)',
  '3A: KNN (Unscaled)',
  '3B: KNN (Standard Scaled)',
  '4A: K-Means (From Scratch)',
  '4B: K-Means (Elbow Method)',
  '5A: SVM Classification',
  '5B: Support Vector Regression',
  '6A: Gaussian Naive Bayes',
  '6B: Decision Tree Classifier',
];

export const FilterBar: React.FC<FilterBarProps> = ({ filters, summary, onChange, onReset }) => {
  const cities = summary?.cities || [];
  const pollutants = summary?.pollutant_columns || ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3'];

  return (
    <section className="filter-bar" aria-label="Interactive Dashboard Filters">
      <div className="field-group">
        <label htmlFor="filter-city">City</label>
        <select
          id="filter-city"
          className="select"
          value={filters.city}
          onChange={(e) => onChange({ city: e.target.value })}
        >
          <option value="all">All Indian Cities ({cities.length})</option>
          {cities.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </div>

      <div className="field-group">
        <label htmlFor="filter-start">Start Date</label>
        <input
          id="filter-start"
          type="date"
          className="input"
          value={filters.startDate}
          min={summary?.date_min}
          max={summary?.date_max}
          onChange={(e) => onChange({ startDate: e.target.value })}
        />
      </div>

      <div className="field-group">
        <label htmlFor="filter-end">End Date</label>
        <input
          id="filter-end"
          type="date"
          className="input"
          value={filters.endDate}
          min={summary?.date_min}
          max={summary?.date_max}
          onChange={(e) => onChange({ endDate: e.target.value })}
        />
      </div>

      <div className="field-group">
        <label htmlFor="filter-pollutant">Pollutant Focus</label>
        <select
          id="filter-pollutant"
          className="select"
          value={filters.pollutant}
          onChange={(e) => onChange({ pollutant: e.target.value })}
        >
          {pollutants.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
          <option value="AQI">AQI</option>
        </select>
      </div>

      <div className="field-group">
        <label htmlFor="filter-model">ML Model Focus</label>
        <select
          id="filter-model"
          className="select"
          value={filters.selectedModel}
          onChange={(e) => onChange({ selectedModel: e.target.value })}
        >
          {MODEL_OPTIONS.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
      </div>

      <div className="field-group">
        <label htmlFor="filter-search">Search Records / Terms</label>
        <input
          id="filter-search"
          type="text"
          className="input"
          placeholder="City, date, AQI_Bucket..."
          value={filters.search}
          onChange={(e) => onChange({ search: e.target.value })}
        />
      </div>

      <div className="field-group">
        <button type="button" className="btn" onClick={onReset} style={{ justifyContent: 'center' }}>
          <RotateCcw size={14} />
          Reset Filters
        </button>
      </div>
    </section>
  );
};
