// loop_masks.js
console.log('[AQE ▶ loop_masks.js] loaded');

async function loopMasks() {
  console.log('▶ loopMasks start');

  // 1️⃣ grab the JSON list of masks
  const jsonEl = document.getElementById('mask_list_json');
  if (!jsonEl) {
    console.error('❌ #mask_list_json not found');
    return;
  }

  let masks;
  try {
    masks = JSON.parse(jsonEl.innerText);
  } catch (e) {
    console.error('❌ failed to parse mask_list_json', e);
    return;
  }
  console.log('Masks:', masks);

  // 2️⃣ find the Gradio dropdown container
  const dd = document.getElementById('mask_dropdown');
  if (!dd) {
    console.error('❌ mask_dropdown container not found');
    return;
  }

  // Helper: dispatch a click event
  const dispatchClick = (el) => {
    el.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    el.dispatchEvent(new MouseEvent('mouseup',   { bubbles: true }));
    el.dispatchEvent(new MouseEvent('click',     { bubbles: true }));
  };

  // 3️⃣ function to select a single mask
  async function selectOne(entry) {
    console.log('  ⏳ selecting', entry);

    // open the dropdown by clicking the wrap-inner
    const opener = dd.querySelector('.wrap-inner');
    if (!opener) throw new Error('❌ wrap-inner not found');
    dispatchClick(opener);
    await new Promise(r => setTimeout(r, 100));

    // type into the input
    const inp = dd.querySelector('input');
    if (!inp) throw new Error('❌ input not found');
    inp.focus();
    inp.value = entry;
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    await new Promise(r => setTimeout(r, 50));

    // commit by pressing Enter
    inp.dispatchEvent(new KeyboardEvent('keydown', {
      key: 'Enter',
      code: 'Enter',
      bubbles: true,
      cancelable: true,
    }));
    await new Promise(r => setTimeout(r, 50));

    inp.blur();
    // let Gradio propagate the change
    await new Promise(r => setTimeout(r, 200));
  }

  // 4️⃣ loop through masks
  for (let i = 0; i < masks.length; i++) {
    try {
      await selectOne(masks[i]);
    } catch (err) {
      console.error('❌ failed to select', masks[i], err);
    }
    // wait 15s
    await new Promise(r => setTimeout(r, 15000));
  }

  console.log('▶ loopMasks done');
}

// expose globally
window.loopMasks = loopMasks;
