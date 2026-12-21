import { Decoration, EditorView, keymap } from '@codemirror/view';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { python } from '@codemirror/lang-python';
import { HighlightStyle, indentUnit, syntaxHighlighting } from '@codemirror/language';
import { tags } from '@lezer/highlight';
import { acceptCompletion, autocompletion, type Completion, type CompletionContext } from '@codemirror/autocomplete';
import { analyze, suggestions } from './code-api';

function complete(context: CompletionContext) {
  const word = context.matchBefore(/\w*/);
  if (!word) return null;
  if (!context.explicit && !word.text && !/[.(,]\s*$/.test(context.state.sliceDoc(0, context.pos))) return null;
  const options: Completion[] = suggestions(context.state.doc.toString(), context.pos);
  for (const option of options) {
    if (!option.detail) continue;
    option.apply = (view, {label}, from, to) => {
      const header = 'from dataset_fixer import ' + label + '\n';
      view.dispatch({
        changes: [{from: 0, insert: header}, {from, to, insert: label}],
        selection: {anchor: header.length + from + label.length},
        userEvent: 'input.complete',
      });
    };
  }
  return options.length ? { from: word.from, options } : null;
}

const documentation = EditorView.decorations.compute(['doc'], state => {
  const { marks } = analyze(state.doc.toString());
  return Decoration.set(marks.map(({from, to, role, path}) => {
    const attributes: Record<string, string> = { 'data-syntax': role };
    if (path) attributes['data-api-path'] = path;
    return Decoration.mark({ attributes }).range(from, to);
  }));
});

const colors = HighlightStyle.define([
  { tag: tags.keyword, color: 'var(--keyword)' },
  { tag: tags.string, color: 'var(--string)' },
  { tag: tags.number, color: 'var(--number)' },
  { tag: [tags.propertyName, tags.className, tags.bool], color: 'var(--name)' },
  { tag: tags.comment, color: 'var(--sl-color-gray-2)', fontStyle: 'italic' },
]);

// Only one editable example executes at a time. Terminating the worker also
// interrupts non-yielding Python loops without cross-origin isolation headers.
let worker: Worker | undefined;
let cancel: (() => void) | undefined;

for (const block of document.querySelectorAll<HTMLElement>('.live')) {
  const input = block.querySelector('textarea')!;
  const original = input.value;
  const program = () => (block.dataset.setup ?? '') + view.state.doc.toString();
  const output = block.querySelector('pre')!;
  const sample = output.textContent || '';
  const report = block.querySelector<HTMLAnchorElement>('.report');
  const originalReport = report?.href;
  const plots = block.querySelector<HTMLElement>('.plots')!;
  const initialPlot = plots.querySelector('figure')?.cloneNode(true);
  function clearPlots() {
    for (const image of plots.querySelectorAll('img')) URL.revokeObjectURL(image.src);
    plots.replaceChildren();
    plots.hidden = true;
  }
  function showPlot(blob: Blob) {
    const url = URL.createObjectURL(blob);
    const number = plots.childElementCount + 1;
    const figure = document.createElement('figure');
    const link = document.createElement('a');
    link.href = url;
    link.target = '_blank';
    link.rel = 'noopener';
    const image = new Image();
    image.src = url;
    image.alt = `Dataset visualization ${number} from this example`;
    const caption = document.createElement('figcaption');
    const open = link.cloneNode(false) as HTMLAnchorElement;
    open.textContent = 'Open full-size plot ↗';
    const download = document.createElement('a');
    download.href = url;
    download.download = `visualization-${number}.png`;
    download.textContent = 'Download PNG ↓';
    caption.append(open, download);
    link.append(image);
    figure.append(link, caption);
    plots.append(figure);
    plots.hidden = false;
  }
  function showReport(url?: string) {
    if (!report) return;
    if (report.href.startsWith('blob:')) URL.revokeObjectURL(report.href);
    report.hidden = !url;
    if (url) report.href = report.querySelector('img')!.src = url;
  }
  const run = block.querySelector<HTMLButtonElement>('[data-run]')!;
  const copy = block.querySelector<HTMLButtonElement>('[data-copy]')!;
  const reset = block.querySelector<HTMLButtonElement>('[data-reset]')!;
  const view = new EditorView({
    parent: input.parentElement!,
    doc: original,
    extensions: [
      python(), syntaxHighlighting(colors), history(), EditorView.lineWrapping,
      documentation, autocompletion({override: [complete], filterStrict: true}),
      indentUnit.of('    '),
      // Escape can be consumed by a selection or the completion menu.
      EditorView.domEventObservers({keydown(event, view) {
        if (event.key === 'Escape') view.setTabFocusMode(2000);
      }}),
      keymap.of([{key: 'Tab', run: acceptCompletion}, indentWithTab, ...defaultKeymap, ...historyKeymap]),
      EditorView.contentAttributes.of({ 'aria-label': input.getAttribute('aria-label')! }),
    ],
  });
  input.replaceWith(view.dom);
  function display(text: string, status: string) {
    output.hidden = !text;
    output.dataset.status = status;
    output.textContent = text;
  }

  let timer: number;
  function finish(text: string, status: string, plot?: Uint8Array<ArrayBuffer>) {
    window.clearTimeout(timer);
    cancel = undefined;
    run.textContent = '▶ Run';
    display(text, status);
    showReport(plot ? URL.createObjectURL(new Blob([plot], {type:'image/png'})) : undefined);
  }
  function stop(reason = 'Stopped') {
    worker?.terminate();
    worker = undefined;
    finish(reason, 'stopped');
  }
  run.disabled = false;
  run.onclick = () => {
    if (cancel === stop) return stop();
    cancel?.();
    cancel = stop;
    clearPlots();
    run.textContent = '■ Stop';
    display(worker ? 'Running…' : 'Loading Python and the sample dataset…', 'busy');
    timer = window.setTimeout(() => stop('Loading timed out. Check your connection and try again.'), 120000);
    worker ??= new Worker('/run-python.js', { type: 'module' });
    worker.onerror = () => stop('Python could not start. Download the example data to run it locally.');
    const current = worker;
    worker.onmessage = async ({ data }) => {
      if (data.status === 'ready') {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => stop('Stopped after 30 seconds.'), 30000);
        display('Running…', 'busy');
      } else if (data.status === 'failed') {
        stop(data.text);
      } else if (data.status === 'done' || data.status === 'error') {
        if (data.charts?.length) {
          display('Rendering plots…', 'busy');
          try {
            const { renderChart } = await import('./render-chart');
            for (const chart of data.charts) {
              const blob = await renderChart(chart);
              if (worker !== current) return;
              showPlot(blob);
            }
          } catch (error) {
            if (worker === current) finish(`Could not display the plot. ${error}`, 'error');
            return;
          }
        }
        finish(data.text || 'Done', data.status, data.plot);
      }
    };
    worker.postMessage({ source: program(), runtime: block.dataset.runtime,
      packages: block.dataset.packages!.split(',') });
  };
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(program());
      copy.textContent = 'Copied';
      setTimeout(() => { copy.textContent = 'Copy'; }, 1400);
    } catch {
      view.dispatch({ selection: {anchor: 0, head: view.state.doc.length} });
      view.focus();
    }
  };
  reset.onclick = () => {
    if (cancel === stop) stop();
    view.dispatch({changes: { from: 0, to: view.state.doc.length, insert: original }});
    display(sample, 'sample');
    clearPlots();
    if (initialPlot) {
      plots.append(initialPlot.cloneNode(true));
      plots.hidden = false;
    }
    showReport(originalReport);
  };
}
