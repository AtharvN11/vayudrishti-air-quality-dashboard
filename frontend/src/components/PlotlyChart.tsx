import React, { useEffect, useRef } from 'react';
// @ts-ignore - plotly.js-dist-min ships prebundled JS
import Plotly from 'plotly.js-dist-min';
import type { ThemeType } from '../types/dashboard';

interface PlotlyChartProps {
  data: any[];
  layout?: Record<string, any>;
  height?: number;
  theme: ThemeType;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({ data, layout = {}, height = 380, theme }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const isDark = theme === 'dark';
    const textColor = isDark ? '#cbd5e1' : '#334155';
    const gridColor = isDark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(15, 23, 42, 0.08)';

    const mergedLayout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {
        family: 'Inter, system-ui, sans-serif',
        color: textColor,
        size: 12,
      },
      margin: { t: 38, r: 22, b: 48, l: 54 },
      height,
      autosize: true,
      xaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        ...(layout.yaxis || {}),
      },
      legend: {
        orientation: 'h',
        y: -0.2,
        x: 0,
        ...(layout.legend || {}),
      },
      ...layout,
    };

    // Re-apply themed axis defaults without clobbering custom axis titles
    mergedLayout.xaxis = { gridcolor: gridColor, zerolinecolor: gridColor, ...(layout.xaxis || {}) };
    mergedLayout.yaxis = { gridcolor: gridColor, zerolinecolor: gridColor, ...(layout.yaxis || {}) };

    Plotly.react(el, data, mergedLayout, {
      responsive: true,
      displayModeBar: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      displaylogo: false,
    });

    const handleResize = () => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    };
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('resize', handleResize);
    };
  }, [data, layout, height, theme]);

  return <div ref={containerRef} style={{ width: '100%', minHeight: `${height}px` }} />;
};
