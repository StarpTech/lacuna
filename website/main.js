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

  const command = document.getElementById('cmd');
  for (const button of document.querySelectorAll('#copy, #ask')) {
    const label = button.textContent;
    const prompt = button.dataset.copy;
    button.addEventListener('click', async () => {
      button.style.minWidth = `${button.offsetWidth}px`;
      try {
        await navigator.clipboard.writeText(prompt ?? command.textContent);
        button.textContent = prompt ? 'Prompt copied' : 'Copied';
      } catch {
        if (!prompt) getSelection().selectAllChildren(command);
        button.textContent = prompt ? 'Copying is blocked' : 'Selected';
      }
      setTimeout(() => { button.textContent = label; button.style.minWidth = ''; }, 2500);
    });
  }
}
