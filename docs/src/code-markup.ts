import { analyze, isType } from './code-api';

export function highlightTypes(element: HTMLElement) {
  const value = element.textContent ?? '';
  const parts = value.split(/('[^']*'|"[^"]*"|\b[A-Za-z_]\w*\b)/g);
  element.replaceChildren(...parts.map(word => {
    if (!isType(word) && !['True', 'False'].includes(word)) return word;
    const type = document.createElement('span');
    type.dataset.syntax = isType(word) ? 'Class' : 'Boolean';
    type.textContent = word;
    return type;
  }));
}

// Expressive Code splits Python across styled text nodes. Retain its markup
// and real whitespace so syntax decorations never change the copied source.
function annotate(block: HTMLElement, setup = '', focusedCall = '') {
  const lines = [...block.querySelectorAll<HTMLElement>('.ec-line .code')];
  if (!lines.length) lines.push(block);
  const source = lines.map(line => line.textContent === '\n' ? '' : line.textContent).join('\n');
  const { marks } = analyze(source, setup, focusedCall);
  let index = 0;
  let offset = 0;
  for (const line of lines) {
    if (line.textContent !== '\n') {
      const walker = document.createTreeWalker(line, NodeFilter.SHOW_TEXT);
      const nodes: Text[] = [];
      while (walker.nextNode()) nodes.push(walker.currentNode as Text);
      for (const node of nodes) {
        const end = offset + node.length;
        const fragment = document.createDocumentFragment();
        let start = offset;
        while (index < marks.length && marks[index].from < end) {
          const { from, to, role, path } = marks[index];
          if (to <= end) index++;
          if (to <= start) continue;
          if (from > start) fragment.append(node.data.slice(start - offset, from - offset));
          const span = document.createElement('span');
          span.textContent = node.data.slice(Math.max(start, from) - offset, to - offset);
          span.dataset.syntax = role;
          if (path && !block.closest('a')) {
            span.dataset.apiPath = path;
            span.tabIndex = 0;
          }
          fragment.append(span);
          start = Math.min(end, to);
          if (end < to) break;
        }
        if (start > offset) {
          fragment.append(node.data.slice(start - offset));
          node.replaceWith(fragment);
        }
        offset = end;
      }
    }
    offset++;
  }
}

export function markExamples() {
  for (const block of document.querySelectorAll<HTMLElement>('main pre[data-language="python"] > code')) {
    const card = block.closest('[data-example]');
    const full = card?.querySelector('details pre code')?.textContent;
    // The operation is always the last step of the standalone script.
    const count = block.querySelectorAll('.ec-line').length;
    const setup = full ? full.trimEnd().split('\n').slice(0, -count).join('\n') + '\n' : '';
    annotate(block, setup, block.closest<HTMLElement>('[data-api-call]')?.dataset.apiCall);
  }
  for (const block of document.querySelectorAll<HTMLElement>('main .native-example details pre code')) annotate(block);
  for (const code of document.querySelectorAll<HTMLElement>('main :not(pre) > code')) {
    if (code.closest('pre, .cm-editor, td span[id]')) continue;
    if (code.closest('a, .parameter-info, td:first-child')) highlightTypes(code);
    else annotate(code);
  }
}
