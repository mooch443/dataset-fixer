// The only application resources sent to the interpreter are public assets.
// Never evaluate examples from URLs, storage or messages from another window.
let interpreter;
async function download(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function start(runtime, packages) {
  const indexURL = new URL(`/python/${runtime}/`, self.location).href;
  const { loadPyodide } = await import(indexURL + 'pyodide.mjs');
  const [py, source, animals] = await Promise.all([
    loadPyodide({ indexURL, packages }),
    download('/python/dataset-fixer.zip'),
    download('/data/animals.zip'),
  ]);
  py.unpackArchive(source, 'zip');
  py.FS.writeFile('/tmp/animals.zip', animals);
  py.runPython(`
from contextlib import chdir
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from tqdm import tqdm

# The WebAssembly runtime has no Python threads for tqdm's optional monitor.
tqdm.monitor_interval = 0
import dataset_fixer

def run_example(code):
    with TemporaryDirectory() as work, chdir(work):
        with ZipFile('/tmp/animals.zip') as archive:
            archive.extractall()
        exec(compile(code, "<example>", "exec"), {"__name__": "__main__"})
`);
  return py;
}

self.onmessage = async ({ data }) => {
  try {
    interpreter ??= await start(data.runtime, data.packages);
  } catch (error) {
    self.postMessage({ status: 'failed', text: `Python failed to load. ${error.message}` });
    return;
  }
  self.postMessage({ status: 'ready' });
  let text = '';
  const batched = line => {
    if (text.length < 32768) text += line.slice(0, 32768 - text.length) + '\n';
  };
  interpreter.setStdout({ batched });
  interpreter.setStderr({ batched });
  try {
    interpreter.globals.set('snippet', data.source);
    interpreter.runPython('run_example(snippet)');
    self.postMessage({ status: 'done', text: text.trimEnd() });
  } catch (error) {
    self.postMessage({ status: 'error', text: text + error.message.slice(-8192) });
  }
};
