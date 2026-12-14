import React, { useEffect, useMemo, useState } from 'react';
import {
  loadDailyRecords,
  loadLeaderboard,
  loadModuleResult,
  loadSummaryBundle,
} from './api/client';
import { FilterBar } from './components/FilterBar';
import { Header } from './components/Header';
import { KpiGrid } from './components/KpiGrid';
import { TABS, TabNav } from './components/TabNav';
import { AirQualityInsightsTab } from './components/tabs/AirQualityInsightsTab';
import { ClassificationTab } from './components/tabs/ClassificationTab';
import { CrossValidationTab } from './components/tabs/CrossValidationTab';
import { DataDictionaryTab } from './components/tabs/DataDictionaryTab';
import { DatasetExplorerTab } from './components/tabs/DatasetExplorerTab';
import { DecisionTreeTab } from './components/tabs/DecisionTreeTab';
import { FeatureImportanceTab } from './components/tabs/FeatureImportanceTab';
import { KmeansClusteringTab } from './components/tabs/KmeansClusteringTab';
import { KnnComparisonTab } from './components/tabs/KnnComparisonTab';
import { LeaderboardTab } from './components/tabs/LeaderboardTab';
import { NaiveBayesTab } from './components/tabs/NaiveBayesTab';
import { OverviewTab } from './components/tabs/OverviewTab';
import { PcaAnalysisTab } from './components/tabs/PcaAnalysisTab';
import { RegressionTab } from './components/tabs/RegressionTab';
import { SvmComparisonTab } from './components/tabs/SvmComparisonTab';
import type {
  DailySummary,
  DecodedDailyRow,
  FilterState,
  LeaderboardData,
  ModeType,
  TabId,
  ThemeType,
} from './types/dashboard';

const THEME_STORAGE_KEY = 'vayudrishti-theme';
const VALID_TAB_IDS = new Set<string>(TABS.map((t) => t.id));

function getInitialTabFromPath(): TabId {
  if (typeof window === 'undefined') return 'overview';
  const seg = window.location.pathname.replace(/^\/+|\/+$/g, '').toLowerCase();
  if (VALID_TAB_IDS.has(seg)) return seg as TabId;
  return 'overview';
}

const MODEL_TO_TAB: Record<string, TabId> = {
  '1A: Simple Linear Regression': 'regression',
  '1B: Polynomial Regression': 'regression',
  '2A: Logistic Regression (No PCA)': 'classification',
  '2B: Logistic Regression (With PCA)': 'pca',
  '3A: KNN (Unscaled)': 'knn',
  '3B: KNN (Standard Scaled)': 'knn',
  '4A: K-Means (From Scratch)': 'kmeans',
  '4B: K-Means (Elbow Method)': 'kmeans',
  '5A: SVM Classification': 'svm',
  '5B: Support Vector Regression': 'regression',
  '6A: Gaussian Naive Bayes': 'naive-bayes',
  '6B: Decision Tree Classifier': 'decision-tree',
};

const INITIAL_FILTERS: FilterState = {
  mode: 'full',
  city: 'all',
  startDate: '',
  endDate: '',
  pollutant: 'PM2.5',
  selectedModel: 'All Models',
  search: '',
};

export function App() {
  const [theme, setTheme] = useState<ThemeType>(() => {
    const saved = typeof window !== 'undefined' ? window.localStorage.getItem(THEME_STORAGE_KEY) : null;
    return saved === 'light' || saved === 'dark' ? saved : 'dark';
  });

  const [activeTab, setActiveTab] = useState<TabId>(getInitialTabFromPath);
  const [filters, setFilters] = useState<FilterState>(INITIAL_FILTERS);
  const [summaryBundle, setSummaryBundle] = useState<any>(null);
  const [leaderboard, setLeaderboard] = useState<LeaderboardData | null>(null);
  const [allDailyRows, setAllDailyRows] = useState<DecodedDailyRow[] | null>(null);
  const [previewOffset, setPreviewOffset] = useState<number>(0);

  const [regressionData, setRegressionData] = useState<any>(null);
  const [classificationData, setClassificationData] = useState<any>(null);
  const [knnData, setKnnData] = useState<any>(null);
  const [svmData, setSvmData] = useState<any>(null);
  const [kmeansData, setKmeansData] = useState<any>(null);
  const [nbData, setNbData] = useState<any>(null);
  const [dtData, setDtData] = useState<any>(null);
  const [featImpData, setFeatImpData] = useState<any>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  // Initial fast load: /api/summary + /api/metrics?module=leaderboard first, then daily_records asynchronously
  useEffect(() => {
    let cancelled = false;
    Promise.all([loadSummaryBundle(filters.mode), loadLeaderboard(filters.mode)])
      .then(([sumRes, lbRes]) => {
        if (cancelled) return;
        setSummaryBundle(sumRes);
        setLeaderboard(lbRes);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err?.message || 'Failed to load /api summary or metrics');
      });

    if (!allDailyRows) {
      loadDailyRecords()
        .then((rows) => {
          if (!cancelled) setAllDailyRows(rows);
        })
        .catch(() => {
          // non-blocking
        });
    }
    return () => {
      cancelled = true;
    };
  }, [filters.mode, allDailyRows]);

  // Lazy-load JSON only when its tab is opened
  useEffect(() => {
    let cancelled = false;
    const mode = filters.mode;
    const loadTab = async () => {
      try {
        if ((activeTab === 'regression' || activeTab === 'svm' || activeTab === 'cross-validation') && !regressionData) {
          const r = await loadModuleResult('regression', mode);
          if (!cancelled) setRegressionData(r);
        }
        if ((activeTab === 'classification' || activeTab === 'pca') && !classificationData) {
          const c = await loadModuleResult('classification_pca', mode);
          if (!cancelled) setClassificationData(c);
        }
        if (activeTab === 'knn' && !knnData) {
          const k = await loadModuleResult('knn', mode);
          if (!cancelled) setKnnData(k);
        }
        if (activeTab === 'svm' && !svmData) {
          const s = await loadModuleResult('svm', mode);
          if (!cancelled) setSvmData(s);
        }
        if (activeTab === 'kmeans' && !kmeansData) {
          const km = await loadModuleResult('kmeans', mode);
          if (!cancelled) setKmeansData(km);
        }
        if (activeTab === 'naive-bayes' && !nbData) {
          const n = await loadModuleResult('naive_bayes', mode);
          if (!cancelled) setNbData(n);
        }
        if (activeTab === 'decision-tree' && !dtData) {
          const d = await loadModuleResult('decision_tree', mode);
          if (!cancelled) setDtData(d);
        }
        if (activeTab === 'feature-importance' && !featImpData) {
          const fi = await loadModuleResult('feature_importance', mode);
          if (!cancelled) setFeatImpData(fi);
        }
      } catch (err: any) {
        if (!cancelled) setErrorMsg(err?.message || 'Failed to load tab metrics');
      }
    };
    loadTab();
    return () => {
      cancelled = true;
    };
  }, [activeTab, filters.mode, regressionData, classificationData, knnData, svmData, kmeansData, nbData, dtData, featImpData]);

  const summary: DailySummary | null = summaryBundle ? summaryBundle.summary || null : null;

  // Client-side filtering over city_day.csv daily rows
  const filteredRows = useMemo(() => {
    if (!allDailyRows) return null;
    let base = allDailyRows;
    if (filters.mode === 'sample' && base.length > 5000) {
      const step = Math.floor(base.length / 5000);
      base = base.filter((_, idx) => idx % step === 0).slice(0, 5000);
    }
    const q = filters.search.trim().toLowerCase();
    return base.filter((r) => {
      if (filters.city !== 'all' && r.city !== filters.city) return false;
      if (filters.startDate && r.date < filters.startDate) return false;
      if (filters.endDate && r.date > filters.endDate) return false;
      if (q) {
        const hit =
          r.city.toLowerCase().includes(q) ||
          r.date.toLowerCase().includes(q) ||
          r.AQI_Bucket.toLowerCase().includes(q);
        if (!hit) return false;
      }
      return true;
    });
  }, [allDailyRows, filters.mode, filters.city, filters.startDate, filters.endDate, filters.search]);

  const filteredStats = useMemo(() => {
    if (!filteredRows || filteredRows.length === 0) return null;
    const citySet = new Set<string>();
    let sumAqi = 0;
    let sumPm25 = 0;
    let nPm25 = 0;
    for (const r of filteredRows) {
      citySet.add(r.city);
      sumAqi += r.AQI;
      if (r['PM2.5'] !== null) {
        sumPm25 += r['PM2.5'];
        nPm25 += 1;
      }
    }
    const latest = filteredRows[filteredRows.length - 1];
    return {
      count: filteredRows.length,
      nCities: citySet.size,
      avgAqi: sumAqi / filteredRows.length,
      avgPm25: nPm25 > 0 ? sumPm25 / nPm25 : 0,
      latestAqi: latest.AQI,
      latestCategory: latest.AQI_Bucket,
      latestCity: latest.city,
    };
  }, [filteredRows]);

  const handleSelectTab = (tab: TabId) => {
    setActiveTab(tab);
    if (typeof window !== 'undefined') {
      const targetPath = tab === 'overview' ? '/' : `/${tab}`;
      window.history.replaceState(null, '', targetPath);
    }
  };

  const handleFilterChange = (patch: Partial<FilterState>) => {
    setPreviewOffset(0);
    setFilters((prev) => ({ ...prev, ...patch }));
    if (patch.selectedModel && MODEL_TO_TAB[patch.selectedModel]) {
      handleSelectTab(MODEL_TO_TAB[patch.selectedModel]);
    }
  };

  const handleSwitchMode = (newMode: ModeType) => {
    if (newMode === filters.mode) return;
    setRegressionData(null);
    setClassificationData(null);
    setKnnData(null);
    setSvmData(null);
    setKmeansData(null);
    setNbData(null);
    setDtData(null);
    setFeatImpData(null);
    setLeaderboard(null);
    setPreviewOffset(0);
    setFilters({ ...INITIAL_FILTERS, mode: newMode });
  };

  const handleExport = (fmt: 'json' | 'csv') => {
    if (!leaderboard) return;
    let blob: Blob;
    let filename: string;
    if (fmt === 'csv') {
      const lines = ['Type,Rank,Assignment,Model,PrimaryScore,Precision_or_RMSE,Recall_or_MAE'];
      leaderboard.classification_leaderboard.forEach((r) => {
        lines.push(`Classification,${r.rank},${r.assignment},"${r.model}",${r.f1_score},${r.precision},${r.recall}`);
      });
      leaderboard.regression_leaderboard.forEach((r) => {
        lines.push(`Regression,${r.rank},${r.assignment},"${r.model}",${r.r2},${r.rmse},${r.mae}`);
      });
      blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
      filename = `vayudrishti_city_day_leaderboard_${filters.mode}.csv`;
    } else {
      blob = new Blob([JSON.stringify({ summary, leaderboard }, null, 2)], { type: 'application/json' });
      filename = `vayudrishti_city_day_report_${filters.mode}.json`;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="app-shell">
      <Header
        mode={filters.mode}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onSwitchMode={handleSwitchMode}
        onExport={handleExport}
      />

      {errorMsg && (
        <div className="alert-box" style={{ marginTop: 14 }}>
          <strong>Notice:</strong> {errorMsg}
        </div>
      )}

      <KpiGrid summary={summary} filteredStats={filteredStats} leaderboard={leaderboard} filters={filters} />

      <FilterBar
        filters={filters}
        summary={summary}
        onChange={handleFilterChange}
        onReset={() => {
          setPreviewOffset(0);
          setFilters((prev) => ({ ...INITIAL_FILTERS, mode: prev.mode }));
        }}
      />

      <TabNav activeTab={activeTab} onSelect={handleSelectTab} />

      <main style={{ marginTop: 8 }}>
        {activeTab === 'overview' && (
          <OverviewTab summary={summary} filteredRows={filteredRows} filters={filters} leaderboard={leaderboard} theme={theme} />
        )}
        {activeTab === 'explorer' && (
          <DatasetExplorerTab
            summary={summary}
            filteredRows={filteredRows}
            pageOffset={previewOffset}
            pageLimit={40}
            onPageChange={setPreviewOffset}
            theme={theme}
          />
        )}
        {activeTab === 'regression' && <RegressionTab data={regressionData} theme={theme} />}
        {activeTab === 'classification' && <ClassificationTab data={classificationData} theme={theme} />}
        {activeTab === 'pca' && <PcaAnalysisTab data={classificationData} theme={theme} />}
        {activeTab === 'knn' && <KnnComparisonTab data={knnData} theme={theme} />}
        {activeTab === 'svm' && (
          <SvmComparisonTab
            svmData={svmData}
            regressionData={regressionData?.variants?.[regressionData?.default_key]}
            theme={theme}
          />
        )}
        {activeTab === 'kmeans' && <KmeansClusteringTab data={kmeansData} theme={theme} />}
        {activeTab === 'naive-bayes' && <NaiveBayesTab data={nbData} theme={theme} />}
        {activeTab === 'decision-tree' && <DecisionTreeTab data={dtData} theme={theme} />}
        {activeTab === 'leaderboard' && <LeaderboardTab data={leaderboard} theme={theme} />}
        {activeTab === 'feature-importance' && <FeatureImportanceTab data={featImpData} theme={theme} />}
        {activeTab === 'cross-validation' && (
          <CrossValidationTab leaderboard={leaderboard} summary={summary} regressionData={regressionData} theme={theme} />
        )}
        {activeTab === 'insights' && (
          <AirQualityInsightsTab summary={summary} filteredRows={filteredRows} mode={filters.mode} theme={theme} />
        )}
        {activeTab === 'data-dictionary' && (
          <DataDictionaryTab
            columns={summaryBundle?.data_dictionary || []}
            naqiBreakpoints={summaryBundle?.naqi_breakpoints || []}
          />
        )}
      </main>
    </div>
  );
}

export default App;
