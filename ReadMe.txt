# Masked Scheduler Extension

A Stable Diffusion extension for AUTOMATIC1111 WebUI that lets you paint, mask, configure, and **schedule** inpainting tasks across multiple regions of an image—so you can set it up and walk away while it processes each mask sequentially.

## Overview

The **Masked Scheduler** extension adds a powerful in-browser canvas tool and a per-mask parameter system to AUTOMATIC1111's Image2Image tab. After painting colored masks on your image, you can calculate and download individual mask files, assign custom prompts and settings to each mask, and then run a looped inpainting process that cycles through all masks automatically.

## Features

* **Color‑based Mask Painting**: Import any image and paint masks directly in the Image2Image UI using multiple brush colors, adjustable opacity, draw/erase/pan modes, undo/redo, zoom, and fit-to-screen controls.
* **Mask Calculation & Preview**: Click **Calculate Masks** to generate separate binary mask canvases for each color; toggle **Show Masks**/**Show Canvas** to inspect masking results before exporting.
* **Download & Sync Masks**: Export all generated masks to a temporary folder via the **Download Masks** button, then refresh your extension UI to load them into a dropdown.
* **Per‑Mask Parameter Configuration**: For each mask (labeled by its color code), set tailored Img2Img parameters—prompt, negative prompt, seed, steps, CFG scale, full‑res vs. only‑masked mode, padding, blur, and extra overrides.
* **Save & Load Projects**: Save your painted canvas and mask layers as named projects; reload them later to continue editing or fine‑tuning masks on subsequent sessions.
* **Import/Export Parameters**: Import the current Img2Img settings into a selected mask or push mask settings back to Img2Img to preview before full batch processing.
* **Automated Mask Looping**: Hit **Start Process** and let the extension loop through all masks with their saved settings, using each inpainting output as the next input—perfect for running unattended.

## Installation

1. Go to your extensions folder inside your Automatic1111 installation.

2. Paste the masked scheduler zip file and unzip it. 

3. Delete the zip file if you want. 

4. Restart the WebUI.

## Usage

1. Switch to the **Image2Image** tab and, inside "masked-scheduler" > "Canvas" upload your source image.
2. Click **Upload Image** to import into the canvas UI.
3. Paint different regions with distinct colors. Adjust brush size, opacity, and use draw/erase/pan tools as needed.

   * **Bug Note**: If a newly painted mask doesn’t appear in **Calculate Masks**, try clicking twice with the same color to register it.
4. Click **Calculate Masks** to generate per-color mask canvases.
5. Toggle **Show Masks**/**Show Canvas** to verify correct mask separation.
6. Click **Download Masks** to save all masks to a temp folder.
7. Switch to the **My Masks** tab and click **Refresh Masks** to load them into the mask dropdown.
8. Select a mask, then configure parameters:

   * Prompt, Negative Prompt
   * Width, Height, Seed, Steps, CFG Scale
   * Inpaint Area (whole vs. only masked), Padding, Blur
   * Additional key=value overrides (not even sure if this works. Probably not. Message me in discord if you needed it).
9. **Save Parameters** for each mask (or **Save All Parameters** to write them all at once).
10. Optionally, **Import from Img2Img** to pull current settings into a mask or **Send to Img2Img** to push mask settings back for testing.
11. Once all masks are configured, click **Start Process**. The extension will sequentially inpaint each mask and produce a composite final image.

## Tips for Best Results

* Use high-contrast, distinct colors for each mask region.
* Utilize the **Test Generate** button to preview one mask in Image2Image before full batching.
* Once you have good settings, set the batch slider and add your base image for proper looping, then leave it running while you go chill for a bit. 

## File Structure

```
extensions/masked-scheduler/
├── MaskGenerator.html        # Canvas UI embedded in IFrame
├── README.md                 # This file
├── install.py                # Installer for the extension
├── javascripts/              # JavaScript helpers for UI and processing
│   ├── send_to_img2img.js
│   └── start_process.js
└── scripts/                  # Python logic and project data
    ├── __init__.py           # Main extension logic (mask handling & scheduling)
    ├── temp/                 # Auto-created: holds downloaded mask PNGs
    ├── saved_projects/       # Auto-created: stores saved canvas & mask projects
    └── mask_parameters.json  # Persisted per-mask parameter storage

**Folder breakdown:**
- `javascripts/`: Place all JavaScript files (e.g., `send_to_img2img.js`, `start_process.js`).
- `scripts/`: Python files and runtime data:
  - `__init__.py`: Core scheduling and mask-handling logic.
  - `temp/` & `saved_projects/`: Auto-generated directories for mask PNGs and project dumps.
  - `mask_parameters.json`: Stores per-mask parameter configurations.
  - `install.py`: Setup script for automated installation if run from this folder.

```

* **Mask Painting**: Uses an offscreen HTML5 canvas; tracks `usedColors` to extract per-color masks.
* **Mask Generation**: Converts each painted color into a binary `ImageData` mask with per-pixel alpha thresholding.
* **Backend Sync**: Masks are POSTed to `/sync_masks_to_temp`, saved to `temp/`, and loaded via Python FastAPI handlers.
* **Scheduling**: A JS `loopMasks()` function iterates through the mask list, calling inpainting scripts via injected Gradio components.

## Troubleshooting

* **No Masks Detected**: Ensure you clicked twice on your last color or refresh the mask list.
* **Parameters Not Applying**: Always click **Save Parameters** after editing controls.
* **Canvas Blank**: Reload the page or restart WebUI; check console for IFrame errors.
* **Mask Projects Not Recognizing Masks**: Increase opacity to 100%, repaint with the color picker once for each mask, then recalculate. Idk why this happens but I wasn't able to fix it.

## Dependencies

* Python 3.8+
* Pillow
* numpy
* gradio (bundled with AUTOMATIC1111)
* FastAPI (for backend mask handlers)

## Credits

Inspired by:

* Agent Scheduler by ArtVentureX
* Two-Shot extension by ashen-sensored

##
