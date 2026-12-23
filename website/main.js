{
  // Wall of text: starts redacted, the button puts the secrets back or cuts them again.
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

  setCut(true);
  toggle.addEventListener('click', () => {
    setCut(!wall.classList.contains('cut'));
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
