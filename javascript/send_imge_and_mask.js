// send_image_and_mask.js
// maskName comes from your dropdown: e.g. "mask_ff0000.png | #ff0000"
function sendImageAndMask(maskName) {
  const app = gradioApp();

  if (!maskName) {
    return console.warn("[TestSend] no mask selected");
  }
  // extract just “mask_xxxxxx.png”
  const filename = maskName.split("|")[0].trim();

  // find the two file-inputs: base image & mask slots
  const imgSlot  = app.querySelector(
    "div#img_inpaint_base input[type='file'], div#img2img_base input[type='file']"
  );
  const maskSlot = app.querySelector(
    "div#img_inpaint_mask input[type='file'], div#img2img_mask input[type='file']"
  );
  if (!imgSlot || !maskSlot) {
    return console.warn("[TestSend] image or mask slot not found");
  }

  // grab the MaskGenerator iframe to get the canvas background
  const iframe = app.querySelector('iframe[src*="MaskGenerator.html"]');
  if (!iframe) {
    return console.warn("[TestSend] iframe not found");
  }
  const idoc = iframe.contentWindow.document;
  const bgCanvas = idoc.getElementById("backgroundCanvas");
  if (!bgCanvas) {
    return console.warn("[TestSend] backgroundCanvas not found");
  }

  // helper: drop a blob into a file-input
  function dropIntoFileInput(inputEl, blob, name) {
    const file = new File([blob], name, { type: "image/png" });
    const dt   = new DataTransfer();
    dt.items.add(file);
    inputEl.files = dt.files;
    inputEl.dispatchEvent(new Event("change", { bubbles: true }));
  }

  // 1️⃣ Only upload the background if no preview <img> exists yet
  const hasPreview = !!app.querySelector(
    "div#img_inpaint_base .image-container img, div#img2img_base .image-container img"
  );
  const continueToMask = () => {
    // 2️⃣ Then fetch & drop the mask, click Send
    const fetchUrl = `/get_mask?name=${encodeURIComponent(filename)}&_=${Date.now()}`;
    console.log(`[TestSend] fetching mask from ${fetchUrl}`);
    fetch(fetchUrl, { cache: "no-store" })
      .then(r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.blob();
      })
      .then(maskBlob => {
        console.log(`[TestSend] dropping mask file: ${filename}`);
        dropIntoFileInput(maskSlot, maskBlob, filename);

        // 3️⃣ Finally click “Send to Img2Img” so your parameters flow too
        setTimeout(() => {
          const sendBtn = Array.from(app.querySelectorAll("button"))
            .find(b => b.innerText.trim() === "Send to Img2Img");
          if (sendBtn) {
            console.log("[TestSend] clicking Send to Img2Img");
            sendBtn.click();
          } else {
            console.warn("[TestSend] Send to Img2Img button not found");
          }
        }, 100);
      })
      .catch(e => console.error("[TestSend] failed to fetch mask:", e));
  };

  if (!hasPreview) {
    console.log("[TestSend] uploading background from canvas");
    bgCanvas.toBlob(bgBlob => {
      dropIntoFileInput(imgSlot, bgBlob, "background.png");
      // give the preview a moment to appear
      setTimeout(continueToMask, 300);
    });
  } else {
    continueToMask();
  }
}
