export type ModeType = 'sample' | 'full';
export type ThemeType = 'dark' | 'light';

export type TabId =
  | 'overview'
  | 'explorer'
  | 'regression'
  | 'classification'
  | 'pca'
  | 'knn'
  | 'svm'
  | 'kmeans'
  | 'naive-bayes'
  | 'decision-tree'
  | 'leaderboard'
  | 'feature-importance'
  | 'cross-validation'
  | 'insights'
  | 'data-dictionary';

export interface FilterState {
  mode: ModeType;
  city: string;
  startDate: string;
  endDate: string;
  pollutant: string;
  selectedModel: string;
  search: string;
}

export interface CityGeoStat {
  city: string;
  state: string;
  latitude: number;
  longitude: number;
  avg_aqi: number;
  max_aqi: number;
  avg_pm25: number;
  avg_pm10: number;
  records: number;
  category: string;
}

export interface DailySummary {
  mode: ModeType;
  dataset_source: string;
  raw_csv_records: number;
  total_records: number;
  n_cities: number;
  n_states: number;
  n_pollutants: number;
  cities: string[];
  date_min: string;
  date_max: string;
  pollutant_columns: string[];
  current_aqi: number;
  current_aqi_category: string;
  current_city: string;
  avg_aqi: number;
  avg_pm25: number;
  avg_pm10: number;
  category_distribution: { category: string; count: number }[];
  cities_geo: CityGeoStat[];
  correlation_matrix: {
    columns: string[];
    values: number[][];
  };
  summary_stats: {
    column: string;
    count: number;
    mean: number;
    std: number;
    min: number;
    median: number;
    max: number;
    missing_count: number;
  }[];
  preprocessing_pipeline: Record<string, any>;
}

export interface CompactDailyRecords {
  cities: string[];
  buckets: string[];
  columns: string[];
  rows: (string | number | null)[][];
}

export interface DecodedDailyRow {
  city: string;
  date: string;
  'PM2.5': number | null;
  PM10: number | null;
  NO2: number | null;
  CO: number | null;
  SO2: number | null;
  O3: number | null;
  AQI: number;
  AQI_Bucket: string;
}

export interface LeaderboardData {
  mode: ModeType;
  best_classification_model: string;
  best_classification_f1: number;
  best_classification_accuracy: number;
  best_regression_model: string;
  best_regression_r2: number;
  classification_leaderboard: {
    rank: number;
    model: string;
    assignment: string;
    accuracy: number;
    balanced_accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number | null;
    cv_f1_mean: number | null;
    cv_f1_scores: number[] | null;
    roc_curve: { fpr: number[]; tpr: number[]; auc: number } | null;
  }[];
  regression_leaderboard: {
    rank: number;
    model: string;
    assignment: string;
    r2: number;
    rmse: number;
    mae: number;
    mse: number;
  }[];
}
