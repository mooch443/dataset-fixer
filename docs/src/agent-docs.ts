/** Plain Markdown views of the same Starlight collection, including every tab. */
import { getCollection, type CollectionEntry } from 'astro:content';
import { readFileSync } from 'node:fs';
import { installCommand } from './install';
import { guideSections } from './guide-sections.mjs';
import { markdownPath } from './markdown-path';
import modelSources from './components/ModelSources.md?raw';
import programs from '../.generated/examples.json';
import release from '../.generated/release.json';
import saved from '../outputs.json';

type Page = CollectionEntry<'docs'>;
const site = import.meta.env.SITE;
const outputs: Record<string, string> = process.env.FIXER_DOCS_PREVIEWS
  ? JSON.parse(readFileSync(process.env.FIXER_DOCS_PREVIEWS, 'utf8')) : saved;
const sections = new Map([['', 'Get started'], ['start', 'Get started']]);
for (const group of guideSections) {
  for (const { slug } of group.items) sections.set(slug, group.label);
}

export function slug({ id }: Page) {
  return id === 'index' ? '' : id;
}

export async function pages() {
  const entries = await getCollection('docs', ({ data }) => !data.draft);
  // Keep the quickstart and guides ahead of the alphabetical reference.
  const order = new Map([...sections.keys()].map((key, index) => [key, index]));
  const rank = (page: Page) => order.get(slug(page)) ?? order.size;
  return entries.sort((a, b) => rank(a) - rank(b) || a.id.localeCompare(b.id));
}

function url(page: Page) {
  return new URL(slug(page) ? `/${page.id}/` : '/', site);
}

export function directory(entries: Page[]) {
  const rows = ['# dataset-fixer', '', `> ${release.ref} · ${entries[0].data.description}`, '',
    `Install with \`${installCommand(release.ref)}\`. Individual pages include Python scripts and their output.`];
  let previous;
  for (const page of entries) {
    const section = sections.get(slug(page)) ?? (page.id.startsWith('api') ? 'API reference' : 'Other guides');
    if (section !== previous) rows.push('', `## ${section}`, '');
    const link = new URL(markdownPath(url(page))!, site);
    rows.push(`- [${page.data.title}](${link}) · ${page.data.description}`);
    previous = section;
  }
  rows.push('', '## Optional', '',
    `- [All pages in one file](${new URL('/llms-full.txt', site)})`,
    `- [${release.hasAdditionalTerms ? 'AGPL-3.0-only' : 'MIT'} license](${new URL('/python/LICENSE.txt', site)})`,
    ...(release.hasAdditionalTerms ? [`- [Section 7 terms](${new URL('/python/ADDITIONAL-TERMS.txt', site)})`] : []),
    `- [Third-party notices](${new URL('/python/THIRD-PARTY.txt', site)})`,
    `- [Source code](https://github.com/mooch443/dataset-fixer/tree/${release.revision})`,
    `- [Contributing with agents](https://github.com/mooch443/dataset-fixer/blob/${release.revision}/AGENTS.md)`);
  return new Response(rows.join('\n') + '\n');
}

function fence(language: string, value: string) {
  return ['```' + language, value.trimEnd(), '```'].join('\n');
}

function example(name: string, apiKey: string | undefined, live: boolean, seen: Set<string>) {
  const program = programs[name as keyof typeof programs];
  const download = apiKey ?? name.replace('/', '-');
  const sections = [`[Complete Python script](/examples/${download}.py)`];
  if (program.photos) sections.push('Extract the [sample dataset](/data/animals.zip) so `animals/data.yaml` is present.');
  if (program.trained || program.task === 'id') {
    const backend = program.task === 'polo' ? 'POLO' : program.backend;
    const target = program.task === 'polo' ? 'point-localization' : 'install-the-backend';
    sections.push(`[${backend} installation](/training/train/#${target})`);
  }
  // Several methods share a single script. Include it once per document and
  // always link the standalone download, even in the combined reference.
  if (!seen.has(name)) {
    sections.push(fence('python', program.script));
    if (outputs[name]) sections.push('Sample output for this operation', fence('text', outputs[name]));
    if (live && program.plot) sections.push(`![${program.plot[1]}](/figures/${program.plot[0]}.png)`);
    seen.add(name);
  }
  return sections.join('\n\n');
}

function render(page: Page, seen: Set<string>) {
  // Translate only the static components supported in our guide and generated API sources.
  const body = page.body!
    .replace(/^import .* from .*;$/gm, '')
    .replace(/<Sections \/>/g, '[All guides and reference pages](/llms.txt)')
    .replace(/<ModelSources \/>/g, () => modelSources)
    .replace(/<TabItem label="([^"]+)">([\s\S]*?)<\/TabItem>/g, (_, label, content) =>
      `\n### ${label}\n\n${content.replace(/^    /gm, '').trim()}\n`)
    .replace(/<\/?(?:Tabs|details|figure|figcaption|div|span)\b[^>]*>/g, '')
    .replace(/<summary>(.*?)<\/summary>/g, '**$1**')
    .replace(/<br\/>/g, ' · ')
    .replace(/<Figure name="([^"]+)" alt="([^"]+)">([\s\S]*?)<\/Figure>/g, '\n![$2](/figures/$1.png)\n\n$3')
    .replace(/<a [^>]+><img [^>]*src="([^"]+)" alt="([^"]+)"[^>]*><\/a>/g, '\n![$2]($1)\n')
    .replace(/<Install(?: extra="(\w+)")? \/>/g, (_, extra) => fence('sh', installCommand(release.ref, extra)))
    // Normalize layout whitespace before inserting executable scripts and printouts.
    .replace(/\n{3,}/g, '\n\n')
    .replace(/<Example name="([^"]+)"(?: apiKey="([^"]+)")?( live)? \/>/g,
      (_, name, key, live) => example(name, key, !!live, seen))
    .replace(/\]\(([#/][^)\s]*)\)/g, (_, path) => {
      const target = new URL(path, url(page));
      // Exact parameter and member fragments are defined on the HTML page.
      if (path.endsWith('/')) target.pathname = markdownPath(target)!;
      return `](${target})`;
    })
    .trim();
  return `# ${page.data.title}\n\n[dataset-fixer ${release.ref}](${url(page)}) · [Documentation index](${new URL('/llms.txt', site)})\n\n${body}\n`;
}

export function document(entries: Page[]) {
  const seen = new Set<string>();
  const body = entries.map(page => render(page, seen)).join('\n---\n\n');
  return new Response(body, entries.length === 1
    ? { headers: { 'Content-Type': 'text/markdown; charset=utf-8' } } : undefined);
}
