import React from 'react';
import type { TabId } from '../types/dashboard';

export const TABS: { id: TabId; label: string; tag?: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'explorer', label: 'Dataset Explorer' },
  { id: 'regression', label: 'Regression', tag: '1A · 1B · 5B' },
  { id: 'classification', label: 'Classification', tag: '2A' },
  { id: 'pca', label: 'PCA Analysis', tag: '2B' },
  { id: 'knn', label: 'KNN Comparison', tag: '3A · 3B' },
  { id: 'svm', label: 'SVM Comparison', tag: '5A · 5B' },
  { id: 'kmeans', label: 'K-Means Clustering', tag: '4A · 4B' },
  { id: 'naive-bayes', label: 'Naive Bayes', tag: '6A' },
  { id: 'decision-tree', label: 'Decision Tree', tag: '6B' },
  { id: 'leaderboard', label: 'Model Leaderboard' },
  { id: 'feature-importance', label: 'Feature Importance' },
  { id: 'cross-validation', label: 'Cross-Validation' },
  { id: 'insights', label: 'Air-Quality Insights' },
  { id: 'data-dictionary', label: 'Data Dictionary' },
];

interface TabNavProps {
  activeTab: TabId;
  onSelect: (tab: TabId) => void;
}

export const TabNav: React.FC<TabNavProps> = ({ activeTab, onSelect }) => {
  return (
    <nav className="tab-nav-wrap" aria-label="Dashboard Sections">
      {TABS.map((t) => (
        <button
          key={t.id}
          type="button"
          className={`tab-pill ${activeTab === t.id ? 'active' : ''}`}
          onClick={() => onSelect(t.id)}
        >
          <span>{t.label}</span>
          {t.tag && (
            <span
              style={{
                fontSize: '0.68rem',
                padding: '1px 6px',
                borderRadius: 999,
                background: activeTab === t.id ? 'rgba(255,255,255,0.22)' : 'var(--bg-elevated)',
                color: activeTab === t.id ? '#fff' : 'var(--text-muted)',
              }}
            >
              {t.tag}
            </span>
          )}
        </button>
      ))}
    </nav>
  );
};
