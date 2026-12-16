/** Keep the release and optional extras identical in HTML and Markdown. */
export function installCommand(ref: string, extra = '') {
  const url = `git+https://github.com/mooch443/dataset-fixer.git@${ref}`;
  return extra ? `pip install "dataset-fixer[${extra}] @ ${url}"` : `pip install ${url}`;
}
