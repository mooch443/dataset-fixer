import { parse, View, type Loader } from 'vega';
import { compile } from 'vega-lite';
import { expressionInterpreter } from 'vega-interpreter';

// Dataset visualizations carry their own annotated PNGs. Never ask the page
// to fetch chart resources or evaluate generated JavaScript from the editor.
async function blocked(): Promise<never> {
  throw new Error('Only embedded images are supported in browser plots.');
}
const loader: Loader = {
  load: blocked, http: blocked, file: blocked,
  async sanitize(uri, options) {
    if (options.context === 'image' && uri.startsWith('data:image/png;base64,')) return { href: uri };
    return blocked();
  },
};

export async function renderChart(json: string): Promise<Blob> {
  const { spec } = compile(JSON.parse(json));
  const view = new View(parse(spec, {}, { ast: true }), {
    renderer: 'none', expr: expressionInterpreter, loader,
  });
  try {
    const canvas = await view.toCanvas(2);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not encode the plot.')));
    });
  } finally {
    view.finalize();
  }
}
