import React from 'react';
import type { ThemeType } from '../types/dashboard';
import { PlotlyChart } from './PlotlyChart';

interface ConfusionMatrixProps {
  matrix: number[][];
  classes: string[];
  title: string;
  theme: ThemeType;
  height?: number;
}

export const ConfusionMatrix: React.FC<ConfusionMatrixProps> = ({
  matrix,
  classes,
  title,
  theme,
  height = 360,
}) => {
  const zText = matrix.map((row) => row.map((v) => String(v)));
  return (
    <PlotlyChart
      theme={theme}
      height={height}
      data={[
        {
          type: 'heatmap',
          z: matrix,
          x: classes,
          y: classes,
          colorscale: theme === 'dark' ? 'Teal' : 'Blues',
          text: zText,
          texttemplate: '%{text}',
          hovertemplate: 'Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>',
          showscale: true,
        },
      ]}
      layout={{
        title: { text: title, font: { size: 14 } },
        xaxis: { title: 'Predicted Category' },
        yaxis: { title: 'Actual Category', autorange: 'reversed' },
        margin: { t: 45, r: 20, b: 65, l: 95 },
      }}
    />
  );
};
