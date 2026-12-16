import { readFileSync } from 'node:fs';
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import terminal from 'starlight-theme-terminal';

const reference = JSON.parse(readFileSync(new URL('./.generated/sidebar.json', import.meta.url)));
const section = (label, prefix, pages) => ({
  label, collapsed: true, items: pages.map(page => ({ slug: `${prefix}/${page}` })),
});

export default defineConfig({
  site: 'https://fixer.potoo.dev',
  redirects: { '/training/tracking/': '/integrations/wandb/' },
  outDir: '../build/fixer.potoo.dev',
  integrations: [
    starlight({
      title: 'dataset-fixer',
      favicon: '/favicon.svg',
      logo: { src: './src/mark.svg' },
      plugins: [terminal()],
      social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/mooch443/dataset-fixer' }],
      components: {
        Hero: './src/components/Home.astro',
        SocialIcons: './src/components/Nav.astro',
      },
      customCss: ['./src/styles/docs.css'],
      sidebar: [
        { label: 'Get started', slug: 'start' },
        section('Loading / Validation', 'loading', ['open', 'validation', 'formats', 'synthetic']),
        section('Exploration', 'exploration', ['inspect', 'split', 'transform', 'export']),
        section('Training', 'training', ['train', 'configure', 'checkpoints']),
        section('Inference', 'inference', ['models', 'predict', 'compare', 'calibrate']),
        section('Plotting', 'plotting', ['datasets', 'predictions', 'reports', 'style']),
        section('W&B · CoreWeave', 'integrations', ['wandb']),
        { label: 'API reference', collapsed: true, items: [
          { label: 'All symbols', slug: 'api' }, ...reference.map(group => ({...group, collapsed: true})),
        ] },
      ],
    }),
  ],
});
