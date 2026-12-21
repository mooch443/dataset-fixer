/** Keep the GitHub install command and optional extras identical in HTML and Markdown. */
export function installCommand(extra = '') {
  const url = 'git+https://github.com/mooch443/dataset-fixer.git';
  return extra ? `pip install "dataset-fixer[${extra}] @ ${url}"` : `pip install ${url}`;
}
