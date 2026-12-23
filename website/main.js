{
  // Example text: the secrets are cut out once on load, the button puts them back or cuts them again.
  const wall = document.getElementById('wall');
  const toggle = document.getElementById('toggle');
  const slips = [...wall.querySelectorAll('s')];

  slips.forEach((s, i) => {
    s.style.setProperty('--i', i);
    s.style.setProperty('--r', `${i % 2 ? -6 : 5}deg`);
  });

  const setCut = (cut) => {
    wall.classList.toggle('cut', cut);
    toggle.textContent = cut ? 'Put the secrets back' : 'Cut the secrets out';
    slips.forEach((s) => {
      s.firstElementChild.ariaHidden = cut;
      s.role = cut ? 'img' : null;
      s.ariaLabel = cut ? 'removed secret' : null;
    });
  };

  let opening;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) setCut(true);
  else {
    wall.classList.add('still');
    setCut(false);
    wall.offsetWidth; // apply the uncut state without its transition
    wall.classList.remove('still');
    opening = setTimeout(setCut, 1000, true);
  }
  toggle.addEventListener('click', () => {
    clearTimeout(opening);
    setCut(!wall.classList.contains('cut'));
  });

  // Light and dark: follows the system until the visitor picks the other one.
  const theme = document.getElementById('theme');
  const system = matchMedia('(prefers-color-scheme: dark)');
  const setTheme = (dark) => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    theme.ariaChecked = dark;
    document.querySelector('meta[name="theme-color"]').content = dark ? '#101118' : '#ffffff';
  };
  const store = (action, ...args) => {
    try { return localStorage[action]('theme', ...args); } catch { return null; }
  };

  setTheme(document.documentElement.dataset.theme === 'dark');
  theme.addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme !== 'dark';
    setTheme(dark);
    if (dark === system.matches) store('removeItem');
    else store('setItem', dark ? 'dark' : 'light');
  });
  system.addEventListener('change', () => {
    if (!store('getItem')) setTheme(system.matches);
  });

  document.querySelectorAll('[data-copy]').forEach((button) => {
    const code = document.getElementById(button.dataset.copy);
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = 'Copied';
      } catch {
        getSelection().selectAllChildren(code);
        button.textContent = 'Selected';
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 2000);
    });
  });
}
