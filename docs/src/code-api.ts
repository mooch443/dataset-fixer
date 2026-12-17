import { pythonLanguage } from '@codemirror/lang-python';
import api from '../.generated/code-api.json' with { type: 'json' };
import symbols from '../.generated/symbols.json' with { type: 'json' };

type Node = ReturnType<typeof pythonLanguage.parser.parse>['topNode'];
type Mark = { from: number; to: number; role: string; path?: string };
const imports: Record<string, string> = Object.assign(Object.create(null), api.imports);
const results: Record<string, string> = api.results;
const keywords: Record<string, Record<string, string>> = api.keywords;
const kinds: Record<string, string> = symbols;
const positional: Record<string, string[]> = api.positional;
const members = new Set(api.members);
const modules = new Set(Object.keys(imports).map(key => key.split('.').slice(0, -1).join('.')));
const builtinTypes = new Set('str int float bool bytes list tuple dict set type object range frozenset'.split(' '));

export function isType(name: string) {
  if (name === 'True' || name === 'False') return false;
  return builtinTypes.has(name) || /^[A-Z]\w*[a-z]/.test(name);
}

// Keep module aliases separate from object types. A keyword belongs to the
// innermost call, even when two nested functions accept the same spelling.
export function analyze(code: string, setup = '', focusedCall = '', cursor = -1) {
  let call: { path: string; args: Node } | undefined;
  let scope = new Map<string, string>();
  const marks: Mark[] = [];
  const classNames = new Set<string>();
  const items = new Map([
    [imports.PredictionResult, imports.ImagePrediction],
    [imports.VideoPredictionResult, imports.VideoPrediction],
  ]);
  let bindings = new Map<string, string>();
  const source = setup + code;
  const text = (node: Node) => source.slice(node.from, node.to);
  const mark = (node: Node, role: string, path?: string) => {
    if (node.from >= setup.length) {
      marks.push({ from: node.from - setup.length, to: node.to - setup.length, role, path });
    }
  };
  function imported(name: string) {
    if (name === 'dataset_fixer') return 'dataset_fixer';
    if (!name.startsWith('dataset_fixer.')) return '';
    const key = name.slice('dataset_fixer.'.length);
    return imports[key] ?? (modules.has(key) ? name : '');
  }

  function visit(node: Node): string {
    if (cursor >= node.from && cursor <= node.to) scope = new Map(bindings);
    const name = text(node);
    const first = node.firstChild;
    const last = node.lastChild;
    if (node.name === 'ImportStatement') {
      const prefix = name.match(/^from\s+([\w.]+)\s+import\b/);
      const start = node.from + (prefix?.[0].length ?? 6);
      for (let item = first; item; item = item.nextSibling) {
        if (item.from < start || item.name !== 'VariableName') continue;
        const root = item;
        while (item.nextSibling?.name === '.' && item.nextSibling.nextSibling) item = item.nextSibling.nextSibling;
        const full = (prefix ? prefix[1] + '.' : '') + source.slice(root.from, item.to);
        const path = full === 'dataclasses.replace' ? full : imported(full);
        const alias = item.nextSibling?.name === 'as' && item.nextSibling.nextSibling;
        bindings.set(text(alias || root), alias || prefix ? path : imported(text(root)));
        const target = path.startsWith('/') ? path : undefined;
        if (kinds[path] === 'Class') classNames.add(text(alias || item));
        const role = target ? kinds[path] : isType(text(item)) ? 'Class' : 'name';
        mark(item, role, target);
        if (alias) {
          mark(alias, role, target);
          item = alias;
        }
      }
      return '';
    }
    if (node.name === 'VariableName') {
      const path = bindings.get(name) ?? imports[name] ?? '';
      const target = path.startsWith('/') ? path : undefined;
      let role = kinds[path] || (isType(name) ? 'Class' : 'name');
      if (bindings.has(name) && role === 'Class' && !classNames.has(name)) role = 'name';
      mark(node, role, target);
      return path;
    }
    if (node.name === 'ConditionalExpression' && first && last) {
      const left = visit(first);
      for (let child = first.nextSibling; child && child.from < last.from; child = child.nextSibling) visit(child);
      const right = visit(last);
      return left === right ? left : '';
    }
    if (node.name === 'MemberExpression' && first && last?.name === 'Subscript') {
      const base = visit(first);
      visit(last);
      return items.get(base) ?? '';
    }
    if (node.name === 'ForStatement' && first && last) {
      const names = node.getChildren('VariableName');
      const iterable = last.prevSibling;
      if (iterable) {
        const collection = visit(iterable);
        const types = collection.startsWith('pair:') ? collection.slice(5).split(',') : [items.get(collection)];
        for (const [i, variable] of names.entries()) {
          if (variable.from < iterable.from) bindings.set(text(variable), types[i] ?? '');
        }
      }
      visit(last);
      return '';
    }
    if (node.name === 'DictionaryExpression') {
      const values = new Set<string>();
      for (let child = first; child; child = child.nextSibling) {
        const value = visit(child);
        if (child.prevSibling?.name === ':') values.add(value);
      }
      const [type] = values;
      return values.size === 1 && type ? 'dict:' + type : '';
    }
    if (node.name === 'MemberExpression' && first && last?.name === 'PropertyName') {
      const base = visit(first);
      const member = text(last);
      if (base.startsWith('dict:') && member === 'items') return 'pair:,' + base.slice(5);
      let path = base.startsWith('/') ? base + '#' + member : imported(base + '.' + member);
      if (focusedCall.endsWith('.' + member) && node.from === setup.length) {
        const owner = imports[focusedCall.slice(0, -member.length - 1)];
        if (owner) path = owner + '#' + member;
      }
      if (!members.has(path) && !kinds[path] && !path.startsWith('dataset_fixer')) path = '';
      mark(last, kinds[path] || (isType(member) ? 'Class' : 'name'), path.startsWith('/') ? path : undefined);
      return results[path] && !kinds[path] ? results[path] : path;
    }
    if (node.name === 'CallExpression' && first && last) {
      const path = visit(first);
      const replacing = path === 'dataclasses.replace';
      if (last.from < cursor && (cursor < last.to || (cursor === last.to && last.lastChild?.name !== ')'))) {
        call = { path, args: last };
      }
      let input = '';
      for (let arg = last.firstChild; arg; arg = arg.nextSibling) {
        if (arg.name === 'VariableName' && arg.nextSibling?.name === 'AssignOp') {
          const owner = replacing ? input : path;
          const anchor = keywords[owner]?.[text(arg)];
          const target = anchor?.startsWith('/') ? anchor : anchor && owner.split('#')[0] + '#' + anchor;
          mark(arg, 'parameter', target);
        } else {
          const value = visit(arg);
          if (arg.prevSibling?.name === '(') input = value;
        }
      }
      // A video export and a dataset select different predict overloads.
      if (path === imports.Dataset + '#export_video') return 'video';
      if (path === imports.Model + '#predict') {
        if (input === 'video') return imports.VideoPredictionResult;
        if (input === imports.Dataset) return imports.PredictionResult;
      }
      if (path === imports.ModelCollection + '#iter_predictions' && input === imports.Dataset)
        return 'pair:' + imports.Model + ',' + imports.PredictionResult;
      if (path.startsWith('pair:')) return path;
      if (replacing) return input;
      return kinds[path] === 'Class' ? path : results[path] ?? '';
    }
    if (node.name === 'AssignStatement' && first?.name === 'VariableName' && last) {
      const value = visit(last);
      bindings.set(text(first), value);
      mark(first, 'name');
      return '';
    }
    if (node.name === 'FunctionDefinition' || node.name === 'ClassDefinition') {
      const outer = bindings;
      bindings = new Map(outer);
      for (let child = first; child; child = child.nextSibling) visit(child);
      bindings = outer;
      if (first?.nextSibling) bindings.set(text(first.nextSibling), '');
      return '';
    }
    if (node.name === 'WithStatement' && first?.nextSibling?.nextSibling?.name === 'as') {
      const call = first.nextSibling;
      const alias = call.nextSibling!.nextSibling;
      const value = visit(call);
      if (alias) bindings.set(text(alias), value);
      if (last) visit(last);
      return '';
    }
    if (['String', 'Comment', 'Number', 'None', 'Boolean'].includes(node.name)) {
      mark(node, node.name);
      return '';
    }
    for (let child = first; child; child = child.nextSibling) {
      if (node.name === 'ParamList' && child.name === 'VariableName') bindings.set(text(child), '');
      visit(child);
    }
    return '';
  }
  visit(pythonLanguage.parser.parse(source).topNode);
  return { marks: marks.sort((a, b) => a.from - b.from), call, scope, classNames };
}

export function suggestions(code: string, cursor: number) {
  const { marks, scope, call, classNames } = analyze(code, '', '', cursor);
  if (marks.some(m => (m.role === 'String' || m.role === 'Comment') && m.from < cursor && m.to >= cursor)) return [];
  const before = code.slice(0, cursor);
  const module = before.match(/\bfrom\s+(dataset_fixer(?:\.\w+)*)\s+import\s+(?:\w+,\s*)*\w*$/);
  const receiver = before.match(/([\w.]+)\.\w*$/);
  const classPrefix = /\b[A-Z]\w*$/.test(before);
  if (call && !receiver && !classPrefix) {
    const { path, args } = call;
    let previous = args.from + 1;
    let index = 0;
    const used = new Set<string>();
    for (let arg = args.firstChild; arg; arg = arg.nextSibling) {
      if (arg.name === ',' && arg.to <= cursor) previous = arg.to;
      if (arg.name === 'VariableName' && arg.nextSibling?.name === 'AssignOp') {
        used.add(code.slice(arg.from, arg.to));
      } else if (arg.nextSibling?.name === ',' && arg.nextSibling.to <= cursor &&
                 arg.prevSibling?.name !== 'AssignOp' && arg.name !== 'Comment') {
        const key = positional[path]?.[index++];
        if (key) used.add(key);
      }
    }
    if (/^\s*\w*$/.test(before.slice(previous)) && !/^\s*=/.test(code.slice(cursor))) {
      return Object.keys(keywords[path] ?? {}).filter(key => !used.has(key))
        .map(label => ({ label, type: 'property', apply: label + '=' }));
    }
  }

  let prefix = module?.[1] ?? '';
  if (receiver) {
    const [root, ...rest] = receiver[1].split('.');
    const base = scope.get(root) ?? root;
    if (!base.startsWith('dataset_fixer')) return [];
    prefix = [base, ...rest].join('.');
  }
  if (prefix) {
    return Object.entries(imports)
      .filter(([name, path]) => kinds[path] === 'Class' && 'dataset_fixer.' + name === prefix + '.' + name.split('.').pop())
      .map(([name]) => ({label: name.split('.').pop()!, type: 'class'}));
  }
  const available = [...classNames].filter(name => kinds[scope.get(name) ?? ''] === 'Class');
  const classes = available.map(label => ({label, type: 'class'}));
  if (!classPrefix) return classes;
  const missing = Object.entries(imports)
    .filter(([name, path]) => !name.includes('.') && kinds[path] === 'Class' && !scope.has(name))
    .map(([label]) => ({label, type: 'class', detail: 'import from dataset_fixer'}));
  return [...classes, ...missing];
}
