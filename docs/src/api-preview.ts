import { highlightTypes, markExamples } from './code-markup';
import symbols from '../.generated/symbols.json';
import entries from '../.generated/tooltips.json';

// Keep the previews in the same bundle as their handlers. A failed dynamic
// import would otherwise disable every subsequent hover on the page.
const kinds: Record<string, string> = symbols;
function markSymbol(element: HTMLElement, target: string) {
  const kind = kinds[target];
  if (kind) element.dataset.apiKind = kind;
}

const title = document.querySelector<HTMLElement>('main h1');
if (title) markSymbol(title, location.pathname);
for (const heading of document.querySelectorAll<HTMLElement>('.sl-markdown-content h3[id]')) {
  markSymbol(heading, location.pathname + '#' + heading.id);
}
for (const link of document.querySelectorAll<HTMLAnchorElement>('a[rel="prev"], a[rel="next"]')) {
  const label = link.querySelector<HTMLElement>('.link-title');
  if (label) markSymbol(label, link.pathname);
}

type Preview = { label: string; code: string; summary: string };
const tip = document.createElement('div');
tip.id = 'api-preview';
tip.setAttribute('role', 'tooltip');
tip.hidden = true;
document.body.append(tip);

let active: HTMLElement | undefined;

function target(element: HTMLElement) {
  if (element instanceof HTMLAnchorElement) return element.pathname + element.hash;
  return element.dataset.apiPath!;
}
let showTimer: number;
let leaveTimer: number;
let scrollTimer: number;
let dismissed: HTMLElement | null = null;

function hide() {
  clearTimeout(showTimer);
  clearTimeout(leaveTimer);
  clearTimeout(scrollTimer);
  if (active) {
    const ids = active.getAttribute('aria-describedby')?.split(' ').filter(id => id !== tip.id);
    if (ids?.length) active.setAttribute('aria-describedby', ids.join(' '));
    else active.removeAttribute('aria-describedby');
  }
  active = undefined;
  tip.hidden = true;
}

function leave() {
  if (tip.hidden) return hide();
  clearTimeout(leaveTimer);
  leaveTimer = window.setTimeout(hide, 125);
}

function dismiss() {
  dismissed = document.querySelector<HTMLElement>('[data-api-path]:hover');
  hide();
}

function show(link: HTMLElement, preview: Preview) {
  const title = document.createElement('div');
  title.textContent = preview.label;
  markSymbol(title, target(link));
  const signature = document.createElement('code');
  signature.textContent = preview.code;
  highlightTypes(signature);
  const body = document.createElement('p');
  for (const [i, text] of preview.summary.split('`').entries()) {
    if (i % 2) {
      const code = document.createElement('code');
      code.textContent = text;
      highlightTypes(code);
      body.append(code);
    } else body.append(text);
  }
  tip.replaceChildren(title, signature, body);
  tip.hidden = false;
  const box = link.getBoundingClientRect();
  const gap = 9;
  const left = Math.max(gap, Math.min(box.left, innerWidth - tip.offsetWidth - gap));
  const below = box.bottom + gap;
  const top = below + tip.offsetHeight <= innerHeight - gap ? below : box.top - tip.offsetHeight - gap;
  tip.style.left = `${left}px`;
  tip.style.top = `${Math.max(gap, top)}px`;
  const describedBy = link.getAttribute('aria-describedby');
  link.setAttribute('aria-describedby', [describedBy, tip.id].filter(Boolean).join(' '));
}

function schedule(link: HTMLElement, delay: number) {
  hide();
  active = link;
  showTimer = window.setTimeout(() => {
    const preview = (entries as Record<string, Preview>)[target(link)];
    if (preview && active === link && link.isConnected) show(link, preview);
  }, delay);
}

for (const link of document.querySelectorAll<HTMLAnchorElement>('.sl-markdown-content a[href]')) {
  if (link.origin !== location.origin || !link.pathname.startsWith('/api/')) continue;
  if (link.classList.contains('sl-anchor-link')) continue;
  markSymbol(link, link.pathname + link.hash);
  link.dataset.apiPath = target(link);
}

// CodeMirror replaces spans while editing. Delegate events so fresh tokens and
// links in complete scripts use the same delay, dismissal and accessible label.
function trigger(event: Event) {
  return event.target instanceof Element ? event.target.closest<HTMLElement>('[data-api-path]') : null;
}
function hover(event: PointerEvent) {
  if (event.pointerType !== 'mouse' || event.buttons) return;
  const link = trigger(event);
  if (link === dismissed) return;
  dismissed = null;
  if (!link) return;
  if (link !== active) schedule(link, 180);
  else clearTimeout(leaveTimer);
}
document.addEventListener('pointerover', hover);
document.addEventListener('pointermove', hover);
document.addEventListener('pointerout', event => {
  const link = trigger(event);
  if (link && active === link && !link.contains(event.relatedTarget as Node) && !link.matches(':focus-visible')) leave();
});
document.addEventListener('focusin', event => {
  const link = trigger(event);
  if (link?.matches(':focus-visible')) schedule(link, 0);
});
document.addEventListener('focusout', event => { if (active && trigger(event) === active) hide(); });
document.addEventListener('click', dismiss);
document.addEventListener('input', hide);
// Dismissing a hovered tooltip can deliver a late pointerleave after the
// next token has already scheduled its preview.
tip.addEventListener('pointerenter', () => clearTimeout(leaveTimer));
tip.addEventListener('pointerleave', () => { if (!tip.hidden) leave(); });
document.addEventListener('keydown', event => { if (event.key === 'Escape') dismiss(); });
window.addEventListener('resize', hide);
// Scrolling can move tokens under a stationary pointer without a pointerover.
// Recheck after scrolling stops, including inside code and output panels.
document.addEventListener('scroll', event => {
  if (event.target === tip) return;
  hide();
  dismissed = null;
  scrollTimer = window.setTimeout(() => {
    const link = document.querySelector<HTMLElement>('[data-api-path]:hover');
    if (!active && link && matchMedia('(hover: hover)').matches) schedule(link, 0);
  }, 180);
}, { capture: true, passive: true });
window.addEventListener('pagehide', () => {
  dismissed = null;
  hide();
});

markExamples();
