import { readFileSync } from 'node:fs';
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import terminal from 'starlight-theme-terminal';
import { guideSections } from './src/guide-sections.mjs';

const reference = JSON.parse(readFileSync(new URL('./.generated/sidebar.json', import.meta.url)));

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
        Head: './src/components/Head.astro',
        EditLink: './src/components/DocLinks.astro',
        Hero: './src/components/Home.astro',
        SocialIcons: './src/components/Nav.astro',
      },
      customCss: ['./src/styles/docs.css'],
      sidebar: [
        { label: 'Get started', slug: 'start' },
        ...guideSections,
        { label: 'API reference', collapsed: true, items: [
          { label: 'All symbols', slug: 'api' }, ...reference.map(group => ({...group, collapsed: true})),
        ] },
      ],
    }),
  ],
});
