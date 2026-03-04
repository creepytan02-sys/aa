// send_to_img2img.js
function updateMaskToImg2Img(
  prompt, negative_prompt,
  width, height,
  checkpoint, vae,
  seed, denoising_strength,
  steps, sampler,
  cfg_scale, controlnet,
  full_res, mask_padding, mask_blur
) {
  const app   = gradioApp();
  const panel = app.querySelector('#tab_img2img') || app;

  // helper for global token-inputs (checkpoint & VAE live in QuickSettings)
  function setGlobalToken(name, selector, val) {
    const ipt = app.querySelector(selector);
    if (!ipt) return console.warn(`[send2img] global ${name} not found: ${selector}`);
    ipt.value = val;
    ipt.dispatchEvent(new Event('input', { bubbles: true }));
    // give Gradio a moment to show its autocomplete menu…
    setTimeout(() => {
      ipt.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      ipt.blur();
    }, 50);
  }
  function setSelect(name, selector, val) {
    const ipt = panel.querySelector(selector);
    if (!ipt) return console.warn(`[send2img] ${name} input not found: ${selector}`);
    ipt.value = val;
    ipt.dispatchEvent(new Event('input', { bubbles: true }));
    setTimeout(() => {
      ipt.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      ipt.blur();
    }, 50);
  }
  
  // helper for simple inputs/sliders in the Img2Img tab
  function setLocal(name, selector, val) {
    const el = panel.querySelector(selector);
    if (!el) return console.warn(`[send2img] local ${name} not found: ${selector}`);
    el.value = val;
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }

  // 1) Prompt / Negative prompt
  setLocal('prompt',        '#img2img_prompt textarea',    prompt);
  setLocal('neg prompt',    '#img2img_neg_prompt textarea',negative_prompt);

  // 2) Width / Height
  setLocal('width #',   '#img2img_width input[type="number"]', width);
  setLocal('width ▶',   '#img2img_width input[type="range"]',  width);
  setLocal('height #',  '#img2img_height input[type="number"]',height);
  setLocal('height ▶',  '#img2img_height input[type="range"]',  height);

  // 3) Checkpoint & VAE (global QuickSettings token-inputs)
  setGlobalToken('checkpoint', 'div#setting_sd_model_checkpoint input.border-none', checkpoint);
  setGlobalToken('vae',        'div#setting_sd_vae            input.border-none', vae);

  // 4) Seed
  setLocal('seed',   '#img2img_seed input[type="number"]', seed);

  // 5) Denoising strength
  setLocal('denoise #', '#img2img_denoising_strength input[type="number"]', denoising_strength);
  setLocal('denoise ▶', '#img2img_denoising_strength input[type="range"]',  denoising_strength);

  // 6) Steps
  setLocal('steps #', '#img2img_steps input[type="number"]', steps);
  setLocal('steps ▶', '#img2img_steps input[type="range"]',  steps);

  // 7) CFG Scale
  setLocal('cfg #', '#img2img_cfg_scale input[type="number"]', cfg_scale);
  setLocal('cfg ▶', '#img2img_cfg_scale input[type="range"]',  cfg_scale);

  // 8) Sampler (local token-input inside Img2Img)
  setSelect('sampler', 'div#img2img_sampling input.border-none', sampler);

  // 9) ControlNet toggle
  const cb = panel.querySelector('div#img2img_controlnet_ControlNet-0_controlnet_enable_checkbox input[type="checkbox"]');
  if (cb) {
    if (cb.checked !== controlnet) cb.click();
  } else {
    console.warn('[send2img] ControlNet checkbox not found; selector may need tweaking');
  }
  // ─── NEW ───
  // 10) full-res radio
  const radio = panel.querySelector(`input[name="radio-img2img_inpaint_full_res"][value="${full_res}"]`);
  if (radio && !radio.checked) radio.click();

  // 11) only-masked padding slider + number
  const padNum   = panel.querySelector('#img2img_inpaint_full_res_padding input[type="number"]');
  const padRange = panel.querySelector('#range_id_195');
  if (padNum) { padNum.value = mask_padding; padNum.dispatchEvent(new Event('input')); }
  if (padRange) { padRange.value = mask_padding; padRange.dispatchEvent(new Event('input')); }

  // 12) mask blur slider + number
  const blurNum   = panel.querySelector('#img2img_mask_blur input[type="number"]');
  const blurRange = panel.querySelector('#range_id_193');
  if (blurNum) { blurNum.value = mask_blur; blurNum.dispatchEvent(new Event('input')); }
  if (blurRange) { blurRange.value = mask_blur; blurRange.dispatchEvent(new Event('input')); }
}

