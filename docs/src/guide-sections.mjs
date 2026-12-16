const section = (label, prefix, pages) => ({
  label, collapsed: true, items: pages.map(page => ({ slug: `${prefix}/${page}` })),
});

export const guideSections = [
  section('Loading / Validation', 'loading', ['open', 'validation', 'formats', 'synthetic']),
  section('Exploration', 'exploration', ['inspect', 'split', 'transform', 'export']),
  section('Training', 'training', ['train', 'configure', 'checkpoints']),
  section('Inference', 'inference', ['models', 'predict', 'compare', 'calibrate']),
  section('Plotting', 'plotting', ['datasets', 'predictions', 'reports', 'style']),
  section('W&B · CoreWeave', 'integrations', ['wandb']),
];
