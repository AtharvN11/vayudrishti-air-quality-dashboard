import React from 'react';

interface TreeNode {
  id: number;
  depth: number;
  samples: number;
  impurity: number;
  class_counts: number[];
  predicted_class: string;
  is_leaf: boolean;
  feature?: string;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

const NodeBox: React.FC<{ node: TreeNode; edgeLabel?: string }> = ({ node, edgeLabel }) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', minWidth: 165 }}>
      {edgeLabel && (
        <span
          style={{
            fontSize: '0.68rem',
            fontWeight: 700,
            color: 'var(--accent-primary)',
            marginBottom: 4,
            padding: '1px 7px',
            borderRadius: 999,
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          {edgeLabel}
        </span>
      )}
      <div
        style={{
          padding: '8px 10px',
          borderRadius: 10,
          border: node.is_leaf ? '1px solid var(--accent-emerald)' : '1px solid var(--accent-primary)',
          background: node.is_leaf ? 'rgba(16, 185, 129, 0.1)' : 'var(--bg-elevated)',
          textAlign: 'center',
          fontSize: '0.75rem',
          width: '100%',
        }}
      >
        <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
          {node.is_leaf ? `Leaf → ${node.predicted_class}` : `${node.feature} <= ${node.threshold}`}
        </div>
        <div style={{ color: 'var(--text-secondary)', marginTop: 3 }}>
          samples: {node.samples} · impurity: {node.impurity}
        </div>
        <div style={{ color: 'var(--text-muted)', fontSize: '0.7rem', marginTop: 2 }}>
          majority: {node.predicted_class}
        </div>
      </div>

      {!node.is_leaf && node.left && node.right && (
        <div
          style={{
            display: 'flex',
            gap: 14,
            marginTop: 12,
            paddingTop: 10,
            borderTop: '1px dashed var(--border-strong)',
          }}
        >
          <NodeBox node={node.left} edgeLabel="True (<=)" />
          <NodeBox node={node.right} edgeLabel="False (>)" />
        </div>
      )}
    </div>
  );
};

export const TreeVisualizer: React.FC<{ tree: TreeNode }> = ({ tree }) => {
  return (
    <div style={{ overflowX: 'auto', padding: '10px 4px' }}>
      <div style={{ display: 'inline-flex', justifyContent: 'center', minWidth: '100%' }}>
        <NodeBox node={tree} />
      </div>
    </div>
  );
};
