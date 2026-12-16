export function markdownPath({ pathname }: URL) {
  return /^\/404(?:\/|\.html)?$/.test(pathname) ? null : pathname.replace(/\/?$/, '/index.md');
}
