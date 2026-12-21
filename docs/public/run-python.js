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
  const [py, source, animals, overview] = await Promise.all([
    loadPyodide({ indexURL, packages }),
    download('/python/dataset-fixer.zip'),
    download('/data/animals.zip'),
    download('/figures/data/overview.png'),
  ]);
  py.unpackArchive(source, 'zip');
  py.FS.writeFile('/tmp/animals.zip', animals);
  py.FS.writeFile('/tmp/overview.png', overview);
  py.runPython(`
from contextlib import chdir
from pathlib import Path
from pyodide.ffi import to_js
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from tqdm import tqdm

# The WebAssembly runtime has no Python threads for tqdm's optional monitor.
tqdm.monitor_interval = 0
import dataset_fixer
from dataset_fixer import static_rendering, visualization
from dataset_fixer.validation_audit import VISUALIZATION_NAME
# The browser worker can only read labels serially. Keep the public examples
# identical to the native scripts and leave explicit reader options intact.
dataset_fixer.Dataset.open.__func__.__kwdefaults__.update(workers=1, progress=False)

# Provide the notebook display hook. All sampling, annotation and chart
# composition still happen inside dataset-fixer.
charts = []
def display_chart(chart, destination=None):
    charts.append(chart.to_json())

static_rendering.display_chart = display_chart

# The native audit saves a PNG as well as displaying the chart. In the
# browser Vega renders that same chart and provides the PNG download.
def finish_chart(chart, *, destination, show, overwrite=False):
    if destination is not None and Path(destination).name == VISUALIZATION_NAME:
        destination = None
    static_rendering.finish_chart(chart, destination=destination, show=show, overwrite=overwrite)

visualization.finish_chart = finish_chart

def run_example(code):
    charts.clear()
    with TemporaryDirectory() as work, chdir(work):
        with ZipFile('/tmp/animals.zip') as archive:
            archive.extractall()
        # Dataset.report reuses this native report for the sample. The native
        # chart renderer is unavailable in WebAssembly.
        reports = Path('animals/reports')
        reports.mkdir(exist_ok=True)
        (reports / 'plots.png').symlink_to('/tmp/overview.png')
        exec(compile(code, "<example>", "exec"), {"__name__": "__main__"})
        output = Path('overview.png')
        return to_js([output.read_bytes() if output.is_file() else None, charts])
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
    // The notebook-style result below replaces the terminal's local PNG path.
    if (/^Visualization: .*\/overview\.png$/.test(line)) return;
    if (/^Validation (skip|repair|load) audit: /.test(line)) return;
    line = line.replace(/\/tmp\/tmp[\w-]{8}(?=\/|$)/g, '.');
    if (text.length < 32768) text += line.slice(0, 32768 - text.length) + '\n';
  };
  interpreter.setStdout({ batched });
  interpreter.setStderr({ batched });
  try {
    interpreter.globals.set('snippet', data.source);
    const [plot, charts] = interpreter.runPython('run_example(snippet)');
    self.postMessage({ status: 'done', text: text.trimEnd(), plot, charts });
  } catch (error) {
    self.postMessage({ status: 'error', text: text + error.message.slice(-8192) });
  }
};
