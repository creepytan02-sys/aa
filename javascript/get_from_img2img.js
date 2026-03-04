// get_from_img2img.js

// Expose this globally so Gradio can call it via _js="getImg2ImgToMask"
function getImg2ImgToMask() {
  const app = gradioApp();

  // 1) Prompt / Negative prompt
  const prompt = app.querySelector('#img2img_prompt textarea')?.value || '';
  const negativePrompt = app.querySelector('#img2img_neg_prompt textarea')?.value || '';

  // 2) Width / Height
  const width  = parseInt(app.querySelector('#img2img_width input[type="number"]')?.value)  || 512;
  const height = parseInt(app.querySelector('#img2img_height input[type="number"]')?.value) || 512;

  // 3) Checkpoint & VAE
  const cpInput    = app.querySelector('div#setting_sd_model_checkpoint input.border-none');
  const checkpoint = (cpInput?.value || cpInput?.title) || '';
  const vaeInput   = app.querySelector('div#setting_sd_vae input.border-none');
  const vae        = (vaeInput?.value || vaeInput?.title)    || '';

  // 4) Seed
  const seed = parseInt(app.querySelector('#img2img_seed input[type="number"]')?.value) || -1;

  // 5) Denoising strength
  const denoising = parseFloat(
    app.querySelector('#img2img_denoising_strength input[type="number"]')?.value
  ) || 0.75;

  // 6) Steps
  const steps = parseInt(app.querySelector('#img2img_steps input[type="number"]')?.value) || 20;

  // 7) CFG Scale
  const cfg = parseFloat(app.querySelector('#img2img_cfg_scale input[type="number"]')?.value) || 7.0;

  // 8) Sampler
  const smpInput = app.querySelector('div#img2img_sampling input.border-none');
  const sampler  = (smpInput?.value || smpInput?.title) || '';

  // 9) ControlNet toggle 
  const panel = app.querySelector('#tab_img2img') || app;
  const cb = panel.querySelector(
    'div#img2img_controlnet_ControlNet-0_controlnet_enable_checkbox input[type="checkbox"]'
  );
  const controlnet = cb ? cb.checked : false;

  // —— NEW PARAMETERS —— 
  // 10) Full-res mode (Whole picture vs Only masked)
  const fullRes = app.querySelector('input[name="radio-img2img_inpaint_full_res"]:checked')
                    ?.value || 'Whole picture';

  // 11) Only-masked padding, pixels
  const maskPadding = parseInt(
    app.querySelector('div#img2img_inpaint_full_res_padding input[type="number"]')?.value
  ) || 0;

  // 12) Mask blur, pixels
  const maskBlur = parseInt(
    app.querySelector('#img2img_mask_blur input[type="number"]')?.value
  ) || 0;

  return [
    prompt,
    negativePrompt,
    width,
    height,
    checkpoint,
    vae,
    seed,
    denoising,
    steps,
    sampler,
    cfg,
    controlnet,
    fullRes,
    maskPadding,
    maskBlur,
    ''
  ];
}

// Optional helper if you need it later:
function dropFile(selector, blob, filename) {
  const inputEl = gradioApp().querySelector(selector);
  if (!inputEl) throw new Error(`dropFile: input not found: ${selector}`);
  const file = new File([blob], filename, { type: 'image/png' });
  const dt   = new DataTransfer();
  dt.items.add(file);
  inputEl.files = dt.files;
  inputEl.dispatchEvent(new Event('change', { bubbles: true }));
}
