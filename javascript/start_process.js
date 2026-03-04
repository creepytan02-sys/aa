// start_process.js
(function() {
  console.log('[AQE ▶ start_process.js] loaded');

  function dispatchClick(el) {
    el.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    el.dispatchEvent(new MouseEvent('mouseup',   { bubbles: true }));
    el.dispatchEvent(new MouseEvent('click',     { bubbles: true }));
  }

  async function selectMask(entry) {
    const dd = document.getElementById('mask_dropdown');
    if (!dd) throw new Error('mask_dropdown not found');
    dispatchClick(dd.querySelector('.wrap-inner'));
    await new Promise(r => setTimeout(r, 100));
    const inp = dd.querySelector('input');
    inp.focus(); inp.value = entry;
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    await new Promise(r => setTimeout(r, 50));
    inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', bubbles: true }));
    await new Promise(r => setTimeout(r, 200));
  }

  function dropFile(selector, blob, filename) {
    const input = gradioApp().querySelector(selector);
    if (!input) throw new Error(`dropFile: input not found: ${selector}`);
    const file = blob instanceof File ? blob : new File([blob], filename, { type: 'image/png' });
    const dt = new DataTransfer(); dt.items.add(file);
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }

  async function sendImageAndMaskPromise(maskName) {
    const expected = maskName.split('|')[0].trim();
    const slot = gradioApp().querySelector('div#img_inpaint_mask input[type="file"]');
    if (slot.files.length) {
      slot.value = '';
      slot.dispatchEvent(new Event('change', { bubbles: true }));
    }
    window.sendImageAndMask(maskName);
    return new Promise(resolve => {
      (function check() {
        if (slot.files.length && slot.files[0].name === expected) return setTimeout(resolve, 100);
        setTimeout(check, 100);
      })();
    });
  }

  // --- begin new helper functions for robust testGenerate ---
  function waitForSelector(sel, timeout = 10000) {
    return new Promise((resolve, reject) => {
      const deadline = Date.now() + timeout;
      (function check() {
        const el = gradioApp().querySelector(sel);
        if (el) return resolve(el);
        if (Date.now() > deadline) return reject(`Timed out waiting for ${sel}`);
        setTimeout(check, 100);
      })();
    });
  }

  async function waitForNewFullRes(initialUrl) {
    const results = await waitForSelector("#img2img_results", 10000);
    let lastSrc = initialUrl;

    return new Promise(resolve => {
      const obs = new MutationObserver(() => {
        const imgs = Array.from(results.querySelectorAll(
          "button.thumbnail-item.thumbnail-small img"
        ));
        const cands = imgs.filter(img => {
          const s = img.src;
          return (
            s !== lastSrc &&
            /\/file=.*\.png$/.test(s) &&
            !/\/Temp\/gradio\//.test(s)
          );
        });
        if (cands.length) {
          obs.disconnect();
          const img = cands[cands.length - 1];
          lastSrc = img.src;
          console.log("[TestGen] Detected correct thumb:", img.src);
          resolve(img);
        }
      });
      obs.observe(results, { childList: true, subtree: true });
    });
  }

  async function testGenerate() {
    const app = gradioApp();
    const panel = app.querySelector('#img2img_results');

    // capture the last thumbnail URL so we only pick a *new* one
    const lastImg = panel.querySelector(
      "button.thumbnail-item.thumbnail-small img[src*='/file=']"
    );
    const initialUrl = lastImg ? lastImg.src : null;
    console.log("[TestGen] initial URL:", initialUrl);

    // click Generate
    dispatchClick(app.querySelector('#img2img_generate'));
    console.log("[TestGen] Clicking Generate…");

    // wait for the correct, non-temp thumbnail
    console.log("[TestGen] Waiting for non-temp thumbnail…");
    const thumb = await waitForNewFullRes(initialUrl);

    // fetch + drop into inpaint base
    console.log("[TestGen] New URL:", thumb.src);
    const blob = await fetch(thumb.src).then(r => r.blob());
    const rawFilename = decodeURIComponent(
      thumb.src.split("/").pop().replace(/^file=/, "")
    );
    console.log("[TestGen] Dropping into Inpaint Upload as", rawFilename);
    dropFile(
      'div#img_inpaint_base input[type="file"], div#img2img_base input[type="file"]',
      blob,
      rawFilename
    );
  }
  // --- end new testGenerate helpers ---

  async function startProcess() {
    console.log('▶ startProcess start');
    let aborted = false;
    const interruptBtn = gradioApp().querySelector('#img2img_interrupt');
    if (interruptBtn) {
      interruptBtn.addEventListener('click', () => {
        aborted = true;
        console.log('[AQE] startProcess aborted by user');
      });
    }

    // Capture original base image once
    let originalBlob = null, originalName = '';
    const extContainer = gradioApp().querySelector('#batch_base_image');
    if (extContainer) {
      const fileInput = extContainer.querySelector('input[type="file"]');
      if (fileInput && fileInput.files.length) {
        originalBlob = fileInput.files[0]; originalName = originalBlob.name;
      } else {
        const imgEl = extContainer.querySelector('img');
        if (imgEl && imgEl.src) {
          const dataUrl = imgEl.src;
          originalBlob = await (await fetch(dataUrl)).blob();
          originalName = 'base.png';
        }
      }
    }
    if (!originalBlob) {
      const inpaintInput = gradioApp().querySelector(
        'div#img_inpaint_base input[type="file"], div#img2img_base input[type="file"]'
      );
      if (inpaintInput && inpaintInput.files.length) {
        originalBlob = inpaintInput.files[0];
        originalName = inpaintInput.files[0].name;
      }
    }

    // Load masks and batch count
    const masks = JSON.parse(document.getElementById('mask_list_json')?.innerText || '[]');
    let batches = 1;
    const wrap = document.getElementById('batch_slider');
    if (wrap) {
      const inp = wrap.tagName === 'INPUT' ? wrap : wrap.querySelector('input');
      batches = inp && inp.value ? parseInt(inp.value) || 1 : 1;
    }
    console.log('Batches:', batches);

    // Main loop: batches then masks
    for (let b = 1; b <= batches; b++) {
      if (aborted) break;
      console.log(`→ Batch ${b}/${batches}`);
      if (b > 1 && originalBlob) {
        console.log('[AQE] restoring original base image for new batch');
        dropFile(
          'div#img_inpaint_base input[type="file"], div#img2img_base input[type="file"]',
          originalBlob,
          originalName
        );
        await new Promise(r => setTimeout(r, 200));
      }
      for (const entry of masks) {
        if (aborted) break;
        console.log('➡ Mask:', entry);
        await selectMask(entry);
        await sendImageAndMaskPromise(entry);
        await new Promise(r => setTimeout(r, 200));
        await testGenerate();
        await new Promise(r => setTimeout(r, 500));
      }
    }

    console.log(aborted ? '▶ startProcess aborted' : '▶ startProcess done');
  }

  window.startProcess = startProcess;
})();
