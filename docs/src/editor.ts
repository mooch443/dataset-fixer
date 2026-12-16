import { EditorView, keymap } from '@codemirror/view';
import { defaultKeymap, history, historyKeymap } from '@codemirror/commands';
import { python } from '@codemirror/lang-python';
import { HighlightStyle, syntaxHighlighting } from '@codemirror/language';
import { tags } from '@lezer/highlight';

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
  const output = block.querySelector('pre')!;
  const run = block.querySelector<HTMLButtonElement>('[data-run]')!;
  const copy = block.querySelector<HTMLButtonElement>('[data-copy]')!;
  const reset = block.querySelector<HTMLButtonElement>('[data-reset]')!;
  const view = new EditorView({
    parent: block,
    doc: original,
    extensions: [
      python(), syntaxHighlighting(colors), history(), EditorView.lineWrapping,
      keymap.of([...defaultKeymap, ...historyKeymap]),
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
  function finish(text: string, status: string) {
    window.clearTimeout(timer);
    cancel = undefined;
    run.textContent = '▶ Run';
    display(text, status);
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
    run.textContent = '■ Stop';
    display(worker ? 'Running…' : 'Loading Python and the sample dataset…', 'busy');
    timer = window.setTimeout(() => stop('Loading timed out. Check your connection and try again.'), 120000);
    worker ??= new Worker('/run-python.js', { type: 'module' });
    worker.onerror = () => stop('Python could not start. Download the example data to run it locally.');
    worker.onmessage = ({ data }) => {
      if (data.status === 'ready') {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => stop('Stopped after 30 seconds.'), 30000);
        display('Running…', 'busy');
      } else if (data.status === 'failed') {
        stop(data.text);
      } else if (data.status === 'done' || data.status === 'error') {
        finish(data.text || 'Done', data.status);
      }
    };
    worker.postMessage({ source: view.state.doc.toString(), runtime: block.dataset.runtime,
      packages: block.dataset.packages!.split(',') });
  };
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(view.state.doc.toString());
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
    display('', 'idle');
  };
}
