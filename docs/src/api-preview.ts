// Keep links usable without JavaScript and load the reference only on first intent.
type Preview = { label: string; code: string; summary: string };
const tip = document.createElement('div');
tip.id = 'api-preview';
tip.setAttribute('role', 'tooltip');
tip.hidden = true;
document.body.append(tip);

let active: HTMLAnchorElement | undefined;
let timer: number;

function hide() {
  clearTimeout(timer);
  if (active) {
    const ids = active.getAttribute('aria-describedby')?.split(' ').filter(id => id !== tip.id);
    if (ids?.length) active.setAttribute('aria-describedby', ids.join(' '));
    else active.removeAttribute('aria-describedby');
  }
  active = undefined;
  tip.hidden = true;
}

function leave() {
  clearTimeout(timer);
  timer = window.setTimeout(hide, 125);
}

function show(link: HTMLAnchorElement, preview: Preview) {
  const title = document.createElement('div');
  title.textContent = preview.label;
  const signature = document.createElement('code');
  signature.textContent = preview.code;
  const body = document.createElement('p');
  for (const [i, text] of preview.summary.split('`').entries()) {
    if (i % 2) {
      const code = document.createElement('code');
      code.textContent = text;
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

function schedule(link: HTMLAnchorElement, delay: number) {
  hide();
  active = link;
  timer = window.setTimeout(async () => {
    try {
      const { default: entries } = await import('../.generated/tooltips.json');
      const preview = (entries as Record<string, Preview>)[link.pathname + link.hash];
      if (preview && active === link) show(link, preview);
    } catch {
      // The reference itself remains available if a previous build's chunk expired.
    }
  }, delay);
}

for (const link of document.querySelectorAll<HTMLAnchorElement>('.sl-markdown-content a[href]')) {
  if (link.origin !== location.origin || !link.pathname.startsWith('/api/')) continue;
  if (link.classList.contains('sl-anchor-link')) continue;
  link.addEventListener('pointerenter', event => {
    if (event.pointerType === 'mouse') schedule(link, 180);
  });
  link.addEventListener('pointerleave', () => {
    if (active === link && !link.matches(':focus-visible')) leave();
  });
  link.addEventListener('focus', () => {
    if (link.matches(':focus-visible')) schedule(link, 0);
  });
  link.addEventListener('blur', () => { if (active === link) hide(); });
  link.addEventListener('click', hide);
}
tip.addEventListener('pointerenter', () => clearTimeout(timer));
tip.addEventListener('pointerleave', leave);
document.addEventListener('keydown', event => { if (event.key === 'Escape') hide(); });
window.addEventListener('resize', hide);
window.addEventListener('scroll', hide, { passive: true });
