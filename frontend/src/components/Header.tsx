import React from 'react';
import { Wind, Sun, Moon, Download, Database } from 'lucide-react';
import type { ModeType, ThemeType } from '../types/dashboard';

interface HeaderProps {
  mode: ModeType;
  theme: ThemeType;
  onToggleTheme: () => void;
  onSwitchMode: (m: ModeType) => void;
  onExport: (fmt: 'json' | 'csv') => void;
}

export const Header: React.FC<HeaderProps> = ({
  mode,
  theme,
  onToggleTheme,
  onSwitchMode,
  onExport,
}) => {
  return (
    <header className="hero-header">
      <div>
        <div className="hero-title-row">
          <div className="hero-logo" aria-hidden="true">
            <Wind size={24} />
          </div>
          <div>
            <h1 className="hero-title">VayuDrishti — India Air Quality Machine Learning Intelligence Dashboard</h1>
            <p className="hero-subtitle">12 machine-learning operations implemented on India’s daily air-quality data</p>
          </div>
        </div>
      </div>

      <div className="hero-actions">
        <span className={`mode-badge ${mode}`} title="Current dataset mode from city_day.csv">
          <Database size={14} />
          {mode === 'sample' ? 'Sample Mode (5K)' : 'Full Demo Mode (city_day.csv)'}
        </span>

        <div style={{ display: 'inline-flex', borderRadius: 10, overflow: 'hidden', border: '1px solid rgba(255,255,255,0.22)' }}>
          <button
            type="button"
            className="btn btn-header"
            style={{
              border: 'none',
              borderRadius: 0,
              background: mode === 'sample' ? 'rgba(245, 158, 11, 0.35)' : 'transparent',
            }}
            onClick={() => onSwitchMode('sample')}
          >
            Sample
          </button>
          <button
            type="button"
            className="btn btn-header"
            style={{
              border: 'none',
              borderRadius: 0,
              background: mode === 'full' ? 'rgba(16, 185, 129, 0.35)' : 'transparent',
            }}
            onClick={() => onSwitchMode('full')}
          >
            Full Demo
          </button>
        </div>

        <button type="button" className="btn btn-header" onClick={() => onExport('csv')} title="Download Leaderboard CSV">
          <Download size={15} />
          CSV
        </button>

        <button type="button" className="btn btn-header" onClick={() => onExport('json')} title="Download Full Results JSON">
          <Download size={15} />
          JSON
        </button>

        <button
          type="button"
          className="btn btn-header"
          onClick={onToggleTheme}
          aria-label="Toggle dark or light theme"
          title={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Theme`}
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          {theme === 'dark' ? 'Light' : 'Dark'}
        </button>
      </div>
    </header>
  );
};
