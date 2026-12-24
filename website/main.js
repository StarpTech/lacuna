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

  const copy = document.getElementById('copy');
  const command = document.getElementById('cmd');
  const label = copy.textContent;
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(command.textContent);
      copy.textContent = 'Copied';
    } catch {
      getSelection().selectAllChildren(command);
      copy.textContent = 'Selected';
    }
    setTimeout(() => { copy.textContent = label; }, 2000);
  });
}
