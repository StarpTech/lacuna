{
  // The secret falls out of the line shortly after the page opens.
  const line = document.getElementById('line');
  const secret = line.querySelector('s');
  const setCut = (cut) => {
    line.classList.toggle('cut', cut);
    secret.firstElementChild.ariaHidden = cut;
    secret.role = cut ? 'img' : null;
    secret.ariaLabel = cut ? 'removed secret' : null;
  };
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  setCut(still);
  if (!still) setTimeout(setCut, 1200, true);

  for (const button of document.querySelectorAll('#copy, .copy, #ask')) {
    const label = button.textContent;
    const prompt = button.dataset.copy;
    const target = document.getElementById(button.dataset.for || 'cmd');
    button.addEventListener('click', async () => {
      button.style.minWidth = `${button.offsetWidth}px`;
      try {
        await navigator.clipboard.writeText(prompt ?? target.textContent);
        button.textContent = prompt ? 'Prompt copied' : 'Copied';
      } catch {
        if (!prompt && target) getSelection().selectAllChildren(target);
        button.textContent = prompt ? 'Copying is blocked' : 'Selected';
      }
      setTimeout(() => { button.textContent = label; button.style.minWidth = ''; }, 2500);
    });
  }

  // Unified agent switcher: swaps both the live dialog mock and the one-line install command.
  const tabs = [...document.querySelectorAll('.tabs [role="tab"]')];
  const panels = [...document.querySelectorAll('.demo [role="tabpanel"]')];
  const plugCmd = document.getElementById('plug-cmd');
  const plugTitle = document.getElementById('plug-title');
  const plugNote = document.getElementById('plug-note');
  const plugDocs = document.getElementById('plug-docs');
  const selectTab = (tab) => {
    const panelId = tab.dataset.panel;
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
    }
    for (const p of panels) {
      p.hidden = p.id !== panelId;
      const out = p.querySelector('.outcome');
      if (out) out.hidden = true;
    }
    if (plugCmd) {
      plugCmd.textContent = tab.dataset.cmd || '';
      plugCmd.scrollLeft = 0;
    }
    if (plugTitle) plugTitle.textContent = tab.dataset.title || '';
    if (plugNote) plugNote.textContent = tab.dataset.note || '';
    if (plugDocs) plugDocs.href = tab.dataset.href || '#';
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', (ev) => {
      if (ev.key !== 'ArrowRight' && ev.key !== 'ArrowLeft') return;
      ev.preventDefault();
      const next = tabs[(i + (ev.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length];
      selectTab(next);
      next.focus();
    });
  });

  // Make each dialog's choices clickable to preview what Lacuna sends or blocks.
  for (const panel of panels) {
    const items = [...panel.querySelectorAll('li:has(> button)')];
    const outcome = panel.querySelector('.outcome');
    for (const item of items) {
      const btn = item.firstElementChild;
      btn.addEventListener('click', () => {
        for (const li of items) li.classList.toggle('on', li === item);
        if (outcome) {
          outcome.dataset.state = btn.dataset.state || '';
          outcome.textContent = btn.dataset.outcome || '';
          outcome.hidden = false;
        }
      });
    }
  }
}
