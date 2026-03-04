// test_generate.js
console.log("[TestGen] script loaded");

// helper to drop a blob into a Gradio file-input
function dropFile(selector, blob, filename) {
  const input = gradioApp().querySelector(selector);
  if (!input) throw new Error(`[TestGen] dropFile: input not found: ${selector}`);
  const file = new File([blob], filename, { type: "image/png" });
  const dt = new DataTransfer();
  dt.items.add(file);
  input.files = dt.files;
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

// wait for a selector to appear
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

// waits until a non-temp thumbnail appears, then returns its <img>
async function waitForNewFullRes(initialUrl) {
  const results = await waitForSelector("#img2img_results", 10000);
  let lastSrc = initialUrl;

  return new Promise(resolve => {
    const obs = new MutationObserver(() => {
      // grab all small thumbnail imgs
      const imgs = Array.from(results.querySelectorAll(
        "button.thumbnail-item.thumbnail-small img"
      ));
      // filter to those that are new, file-based PNGs, and *not* in Temp/gradio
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

  // 0) Grab the current final-preview URL (if any)
  const resultsPanel = app.querySelector("#img2img_results");
  let initialUrl = null;
  if (resultsPanel) {
    const lastImg = resultsPanel.querySelector(
      "button.thumbnail-item.thumbnail-small img[src*='/file=']"
    );
    if (lastImg) {
      initialUrl = lastImg.src;
      console.log("[TestGen] initial URL:", initialUrl);
    }
  }

  // 1) Click Generate
  const genBtn = app.querySelector("#img2img_generate");
  if (!genBtn) throw new Error("[TestGen] Generate button not found");
  console.log("[TestGen] Clicking Generate…");
  genBtn.click();

  // 2) Wait for the *new* correct thumbnail
  console.log("[TestGen] Waiting for non-temp thumbnail…");
  const thumb = await waitForNewFullRes(initialUrl);

  // 3) Download + drop into Inpaint Upload
  console.log("[TestGen] New URL:", thumb.src);
  const blob = await fetch(thumb.src).then(r => r.blob());
  const rawFilename = decodeURIComponent(
    thumb.src.split("/").pop().replace(/^file=/, "")
  );
  console.log("[TestGen] Dropping into Inpaint Upload as", rawFilename);
  dropFile(
    "div#img_inpaint_base input[type='file']",
    blob,
    rawFilename
  );

  console.log("[TestGen] Done.");
}

// expose to window
window.testGenerate = testGenerate;

