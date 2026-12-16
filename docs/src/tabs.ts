// Use Starlight's own labels, storage keys and accessible panel switcher.
// A page with a smaller set of choices must not erase the saved preference.
type Group = HTMLElement & {
  tabs: HTMLAnchorElement[];
  switchTab(tab: HTMLAnchorElement, index: number, sync: boolean): void;
};
const prefix = 'starlight-synced-tabs__';
const groups = Array.from(document.querySelectorAll<Group>('starlight-tabs[data-sync-key]'));

function select(key: string, label: string) {
  for (const group of groups) {
    if (group.dataset.syncKey !== key) continue;
    const index = group.tabs.findIndex(tab => tab.textContent?.trim() === label);
    if (index >= 0 && group.tabs[index].getAttribute('aria-selected') !== 'true') {
      group.switchTab(group.tabs[index], index, false);
    }
  }
}

if (groups.length) customElements.whenDefined('starlight-tabs').then(() => {
  for (const group of groups) {
    const key = group.dataset.syncKey!;
    // Starlight skips a click on an already selected tab. On a partial list,
    // the reader can still choose its visible fallback as the new default.
    for (const tab of group.tabs) tab.addEventListener('click', () => {
      const label = tab.textContent!.trim();
      try {
        if (localStorage.getItem(prefix + key) === label) return;
        localStorage.setItem(prefix + key, label);
      } catch {
        // Preferences still apply on this page if storage is disabled.
      }
      select(key, label);
    });
  }
  window.addEventListener('storage', ({ key, newValue }) => {
    if (key?.startsWith(prefix) && newValue) select(key.slice(prefix.length), newValue);
  });
  const restore = () => {
    for (const key of new Set(groups.map(group => group.dataset.syncKey!))) {
      try {
        const label = localStorage.getItem(prefix + key);
        if (label) select(key, label);
      } catch { /* No persistent storage available. */ }
    }
  };
  window.addEventListener('pageshow', restore);
  restore();
});
