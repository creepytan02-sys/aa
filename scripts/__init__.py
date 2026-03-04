import os
import sys
import numpy as np
from PIL import Image
from modules import scripts
import gradio as gr
from modules.processing import StableDiffusionProcessingImg2Img
import time
import base64
import json
import modules.shared as shared
from fastapi.responses import FileResponse


version_id = int(time.time())  # cache-busting timestamp



# Add the scripts directory to the system path
scripts_dir = os.path.dirname(os.path.abspath(__file__))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)


TEMP_MASK_FOLDER = os.path.join(scripts_dir, "temp")
os.makedirs(TEMP_MASK_FOLDER, exist_ok=True)

SAVED_PROJECTS_FOLDER = os.path.join(scripts_dir, "saved_projects")
os.makedirs(SAVED_PROJECTS_FOLDER, exist_ok=True)


def safe_int(val, default=0):
    try:
        return int(val)
    except:
        return default

def safe_float(val, default=0.0):
    try:
        return float(val)
    except:
        return default

def safe_bool(val):
    return str(val).lower() in ["true", "1", "yes"]


class MaskSchedulerScript(scripts.Script):
    def __init__(self):
        super().__init__()
        self.masks = []
        self.parameters = []
        self.current_mask_id = 0

    def get_checkpoint_list(self):
        try:
            import modules.sd_models
            return [model.title for model in modules.sd_models.checkpoints_list.values()]
        except:
            return ["None"]

    def get_vae_list(self):
        try:
            import modules.shared_items
            return [vae for vae in modules.shared_items.sd_vae_items()]
        except:
            return ["None"]

    def get_sampler_list(self):
        try:
            from modules.sd_samplers import all_samplers
            return [sampler.name for sampler in all_samplers]
        except:
            return ["Euler a", "Euler", "LMS", "Heun", "DPM2", "DPM2 a", "DPM++ 2S a", "DPM++ 2M",
                    "DPM++ SDE", "DPM fast", "DPM adaptive", "LMS Karras", "DPM2 Karras",
                    "DPM2 a Karras", "DPM++ 2S a Karras", "DPM++ 2M Karras", "DPM++ SDE Karras",
                    "DDIM", "PLMS"]


    def title(self): 
        return "Masked Scheduler"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False
    
    
    def load_temp(self):
        """
        Loads PNG masks from the temp folder.
        """
        from PIL import Image

        mask_files = [f for f in os.listdir(TEMP_MASK_FOLDER) if f.lower().endswith(".png")]
        if not mask_files:
            return [], "No masks found in temp folder."

        loaded_masks = []

        for i, fname in enumerate(mask_files):
            path = os.path.join(TEMP_MASK_FOLDER, fname)
            try:
                image = Image.open(path).convert("RGB")
                mask = MaskInfo(
                    id=i,
                    color=(0, 0, 0),  # Default color; adjust as needed
                    color_name=fname,
                    mask=image,
                    area_percentage=100.0
                )
                loaded_masks.append(mask)
            except Exception as e:
                print(f"Error loading mask {fname}: {e}")

        self.masks = loaded_masks
        choices = [f"Mask {m.id + 1}: {m.color_name}" for m in loaded_masks]
        return choices, ""

    def _get_send_values(self, mask_name):
        """
        Safely extract our 12 parameters for send-to-img2img,
        returning defaults of the correct types if missing.
        """
        defaults = {
            "prompt": "",
            "negative_prompt": "",
            "width": 512,
            "height": 512,
            "checkpoint": None,
            "vae": None,
            "seed": -1,
            "denoising_strength": 0.75,
            "steps": 20,
            "sampler": None,
            "cfg_scale": 7.0,
            "controlnet": False,
        }

        if isinstance(mask_name, list):
            mask_name = mask_name[0]

        vals = self.per_mask_inputs.get(mask_name, defaults)
        # merge with defaults so every key exists
        merged = {**defaults, **vals}

        return [
        merged["prompt"],
        merged["negative_prompt"],
        int(merged["width"]),
        int(merged["height"]),
        merged["checkpoint"],
        merged["vae"],
        int(merged["seed"]),
        float(merged["denoising_strength"]),
        int(merged["steps"]),
        merged["sampler"],
        float(merged["cfg_scale"]),
        bool(merged["controlnet"]),
        merged.get("full_res",      "Whole picture"),
        int(merged.get("mask_padding", 0)),
        int(merged.get("mask_blur",    0)),
        ]



    def save_parameters_to_file(self):
        file_path = os.path.join(scripts_dir, "mask_parameters.json")
        with open(file_path, "w") as f:
            json.dump(self.per_mask_inputs, f, indent=4)

    def load_parameters_from_file(self):
        file_path = os.path.join(scripts_dir, "mask_parameters.json")
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                self.per_mask_inputs = json.load(f)

    def apply_to_all_and_refresh(self, mask_name, *vals):
        # 1) Store the values for the currently selected mask
        self.store_fields(mask_name, *vals)

        # 2) Propagate those same values to every other mask in the temp folder
        mask_files = [f for f in os.listdir(TEMP_MASK_FOLDER) if f.lower().endswith(".png")]
        for fname in mask_files:
            hex_part = fname.replace("mask_", "").replace(".png", "").lower()
            # only names of the form "mask_<HEX>.png" become dropdown entries
            if len(hex_part) == 6:
                dropdown_name = f"{fname} | #{hex_part}"
                if dropdown_name != mask_name:
                    # copy the just‑stored values into that entry
                    self.per_mask_inputs[dropdown_name] = self.per_mask_inputs[mask_name].copy()

        # 3) Return the UI update for the selected mask so the controls refresh immediately
        return self.ui_on_mask_change(mask_name)

    def apply_params_to_others(self, current_mask_name):
        if isinstance(current_mask_name, list):
            current_mask_name = current_mask_name[0]

        if current_mask_name not in self.per_mask_inputs:
            return

        base_params = self.per_mask_inputs[current_mask_name]

        for mask_name in self.per_mask_inputs:
            if mask_name != current_mask_name:
                self.per_mask_inputs[mask_name] = base_params.copy()


    def ui_on_mask_change(self, mask_name):
    # coerce lists  
        if isinstance(mask_name, list):
            mask_name = mask_name[0]
        # protect against None
        if mask_name is None:
            # return one “empty” preview plus default‑typed params
            default_color_html = '<div style="width:20px;height:20px;border:1px solid#888;"></div>'
            return [ default_color_html,
                    "",      # prompt
                    "",      # negative_prompt
                    512,     # width
                    512,     # height
                    None,    # checkpoint
                    None,    # vae
                    -1,      # seed
                    0.75,    # denoising_strength
                    20,      # steps
                    None,    # sampler
                    7.0,     # cfg_scale
                    False,   # controlnet
                    ""       # extras
                ]
        color = mask_name.split("|")[1].strip() if "|" in mask_name else "#000000"
        html = f"<div style='width: 20px; height: 20px; background-color: {color}; border: 1px solid #888;'></div>"
        params = self.per_mask_inputs.get(mask_name, {})
        return [html] + [
            params.get("prompt", ""),
            params.get("negative_prompt", ""),
            params.get("width", 512),
            params.get("height",512),
            params.get("checkpoint", None),
            params.get("vae", None),
            params.get("seed", -1),
            params.get("denoising_strength",0.75),
            params.get("steps",20),
            params.get("sampler",None),
            params.get("cfg_scale",7),
            params.get("controlnet",False),
            params.get("full_res","Whole picture"),
            params.get("mask_padding",0),
            params.get("mask_blur",0),
            params.get("extras","")
        ]


    def store_fields(self, mask_name, *vals):
        if isinstance(mask_name, list):
            mask_name = mask_name[0]
        self.per_mask_inputs[mask_name] = {
        "prompt":      vals[0],
        "negative_prompt": vals[1],
        "width":       vals[2],
        "height":      vals[3],
        "checkpoint":  vals[4],
        "vae":         vals[5],
        "seed":        vals[6],
        "denoising_strength": vals[7],
        "steps":       vals[8],
        "sampler":     vals[9],
        "cfg_scale":   vals[10],
        "controlnet":  vals[11],
        "full_res":    vals[12],
        "mask_padding":vals[13],
        "mask_blur":   vals[14],
        "extras":      vals[15],
        }



    def _save_and_store(self, mask_name, *vals):
        self.store_fields(mask_name, *vals)
        self.save_parameters_to_file()
        print("[SAVE] Parameters saved:", self.per_mask_inputs.keys())

    def load_and_refresh(self, selected_mask):
        self.load_parameters_from_file()
        print("[LOAD] Parameters loaded:", self.per_mask_inputs.keys())

        # If the selected mask exists in saved params, update it
        if selected_mask in self.per_mask_inputs:
            print(f"[LOAD] Found parameters for {selected_mask}")
        else:
            print(f"[LOAD] No parameters found for {selected_mask}")
            self.per_mask_inputs[selected_mask] = {}  # Prevent crash on UI

        return self.ui_on_mask_change(selected_mask)

    def _parse_extras(self, extras: str):
        """
        Convert a comma-separated "key=value" string into a dict.
        e.g. "steps=50,seed=42,sd_model_checkpoint=Anything-V3"
        """
        out = {}
        if not extras:
            return out
        for part in extras.split(","):
            if "=" not in part:
                continue
            key, val = part.split("=", 1)
            key = key.strip()
            val = val.strip()
            # try int, then float, then bool, otherwise keep string
            if val.isdigit():
                parsed = int(val)
            else:
                try:
                    parsed = float(val)
                except ValueError:
                    if val.lower() in ("true", "false"):
                        parsed = val.lower() == "true"
                    else:
                        parsed = val
            out[key] = parsed
        return out

    def import_from_img2img(self, mask_name):
        if isinstance(mask_name, list):
            mask_name = mask_name[0]

        vals = {
            "prompt": getattr(shared, "prompt", ""),
            "negative_prompt": getattr(shared, "negative_prompt", ""),
            "width": getattr(shared, "width", 512),
            "height": getattr(shared, "height", 512),
            "checkpoint": getattr(shared.opts, "sd_model_checkpoint", None),
            "vae": getattr(shared.opts, "sd_vae", None),
            "seed": getattr(shared, "seed", -1),
            "denoising_strength": getattr(shared, "denoising_strength", 0.75),
            "steps": getattr(shared, "steps", 20),
            "sampler": getattr(shared, "sampler_name", "Euler a"),
            "cfg_scale": getattr(shared, "cfg_scale", 7),
            "controlnet": False,
            "extras": ""
        }

        self.per_mask_inputs[mask_name] = vals

        print(f"[IMPORT] Imported shared img2img state into: {mask_name}")
        return self.ui_on_mask_change(mask_name)

    def send_to_img2img(self, mask_name):
            # protect against None
        if not mask_name:
            # no mask selected — just return defaults
            return self._get_send_values("dummy‑key‑that-falls‑back‑to‑defaults")
        # ensure mask_name is a string
        if isinstance(mask_name, list):
            mask_name = mask_name[0]

        # load parameters on‐demand if needed
        if mask_name not in self.per_mask_inputs:
            self.load_and_refresh(mask_name)

        # now fetch the typed list
        return self._get_send_values(mask_name)

# inside AutoQualityEnhancerScript

    def _save_everything(self, *args):
        # we’ve already accumulated every mask’s settings in self.per_mask_inputs
        self.save_parameters_to_file()
        print("[SAVE ALL] wrote all masks to mask_parameters.json")


    def ui(self, is_img2img):
        self.img2img_refs = {}
        self.mask_dropdown_choices = []
        self.per_mask_inputs = {}

        with gr.Group():
            # 1️⃣ Inject both of your extension scripts *before* any button.click() calls
            gr.HTML(
            value=f'<script src="/file=extensions/masked-scheduler/send_to_img2img.js?v={version_id}"></script>'
            )
            gr.HTML(
            value=f'<script src="/file=extensions/masked-scheduler/get_from_img2img.js?v={version_id}"></script>'
            )
            # inject our new helper for Test Send Img & Mask
            gr.HTML(
                value=f'<script src="/file=extensions/masked-scheduler/send_image_and_mask.js?v={version_id}"></script>'
            )
            gr.HTML(
                value=f'<script src="/file=extensions/masked-scheduler/start_process.js?v={version_id}"></script>'
            )
            gr.HTML(value=f'<script src="/file=extensions/masked-scheduler/test_generate.js?v={version_id}"></script>'
            )
            # inject our new loop_masks helper
            gr.HTML(
                value=f'<script src="/file=extensions/masked-scheduler/loop_masks.js?v={version_id}"></script>'
            )

        
        with gr.Group():
            # Place this at the top of your ui() function or at least before the refresh_btn.click(...) call

            def load_mask_dropdown():
                folder = TEMP_MASK_FOLDER
                items = []
                html = "<div style='max-height:200px; overflow:auto;'>"
                for fname in os.listdir(folder):
                    if not fname.lower().endswith(".png"):
                        continue
                    color_code = fname.replace("mask_", "").replace(".png", "")
                    items.append(fname)
                    html += f"""
                    <div style='display:flex; align-items:center; margin-bottom:5px;'>
                        <div style='width:18px; height:18px; background-color:#{color_code}; margin-right:8px;'></div>
                        <span>{fname}</span>
                    </div>"""
                html += "</div>"
                self.mask_dropdown_choices = items
                return items or ["No masks found"], html

            def get_mask_dropdown_choices():
                mask_files = [f for f in os.listdir(TEMP_MASK_FOLDER) if f.lower().endswith(".png")]
                dropdown_items = []
                for fname in mask_files:
                    hex_part = fname.replace("mask_", "").replace(".png", "").lower()
                    if len(hex_part) == 6:
                        dropdown_items.append(f"{fname} | #{hex_part}")
                return dropdown_items or ["No masks found"]

            # inside ui(), right after defining refresh_btn:
            def refresh_masks_and_init():
                choices = get_mask_dropdown_choices()
                for name in choices:
                    if name not in self.per_mask_inputs:
                        self.per_mask_inputs[name] = {}
                # return a tuple: first updates the dropdown, second updates the hidden JSON
                return (
                    gr.update(choices=choices),
                    gr.update(value=json.dumps(choices))
                )


            def get_color_from_mask_name(mask_name):
                if "|" in mask_name:
                    _, hex_part = mask_name.split("|")
                    return hex_part.strip()
                return "#000000"

            with gr.Accordion("Masked-Scheduler", open=False):

                with gr.Tabs():  # 🛠 FIXED: Wrap TabItems in Tabs
                    with gr.TabItem("Canvas"):
                        canvas_iframe = gr.HTML(value=f"""
                            <iframe src="/file=extensions/masked-scheduler/MaskGenerator.html?v={version_id}" 
                                    width="100%" height="600px"></iframe>
                        """)

                    with gr.TabItem("My Masks"):

                        refresh_btn = gr.Button("Refresh Masks")

                        # Select mask dropdown with color in label
                        mask_dropdown = gr.Dropdown(
                            label="Select Mask",
                            choices=get_mask_dropdown_choices(),
                            value=get_mask_dropdown_choices()[0] if get_mask_dropdown_choices() else None,
                            interactive=True,
                            elem_id="mask_dropdown"
                        )                    
                        # Color preview (separate from dropdown)
                        color_preview = gr.HTML(value="<div style='width: 20px; height: 20px; border: 1px solid #888;'></div>")
                        with gr.Row():
                            save_selected = gr.Button("Save Parameters")      # only the selected mask
                            save_all      = gr.Button("Save All Parameters")  # every mask
                        load_button = gr.Button("Load Parameters")
                        apply_to_others_button = gr.Button("Apply to All Other Masks")

                        # Parameters UI
                        my_prompt = gr.Textbox(label="Prompt", lines=3)
                        my_negative_prompt = gr.Textbox(label="Negative Prompt", lines=2)
                        my_width = gr.Slider(label="Width", minimum=64, maximum=2048, value=512, step=8)
                        my_height = gr.Slider(label="Height", minimum=64, maximum=2048, value=512, step=8)
                        my_checkpoint = gr.Dropdown(label="Checkpoint", choices=self.get_checkpoint_list())
                        my_vae = gr.Dropdown(label="VAE", choices=self.get_vae_list())
                        my_seed = gr.Number(label="Seed", value=-1, precision=0)
                        my_denoising = gr.Slider(label="Denoising Strength", minimum=0, maximum=1, value=0.75, step=0.01)
                        my_steps = gr.Slider(label="Steps", minimum=1, maximum=150, value=20, step=1)
                        my_sampler = gr.Dropdown(label="Sampler", choices=self.get_sampler_list())
                        my_cfg = gr.Slider(label="CFG Scale", minimum=1, maximum=30, value=7, step=0.5)
                        my_controlnet = gr.Checkbox(label="Use ControlNet", value=False)
                        # ─── right after you create the 4 new controls ───
                        my_full_res    = gr.Radio(
                            choices=["Whole picture","Only masked"],
                            label="Inpaint area",
                            value="Whole picture"
                        )
                        my_mask_padding = gr.Slider(
                            minimum=0, maximum=256, step=4, label="Only masked padding (px)", value=0
                        )
                        my_mask_blur   = gr.Slider(
                            minimum=0, maximum=64,  step=1, label="Mask blur (px)",       value=0
                        )
                        my_extras = gr.Textbox(label="Additional Parameters", lines=2)


                        # now assemble the full list of all 16 parameters
                        input_fields = [
                            my_prompt,
                            my_negative_prompt,
                            my_width,
                            my_height,
                            my_checkpoint,
                            my_vae,
                            my_seed,
                            my_denoising,
                            my_steps,
                            my_sampler,
                            my_cfg,
                            my_controlnet,

                            # the three new ones
                            my_full_res,
                            my_mask_padding,
                            my_mask_blur,

                            # extras always last
                            my_extras,
                        ]
                        for f in input_fields:
                            f.change(
                                fn=lambda *args: self.store_fields(args[0], *args[1:]) 
                                    if isinstance(args[0], str) else None,
                                inputs=[mask_dropdown] + input_fields,
                                outputs=[]
                            )


                        import_btn = gr.Button("Import from Img2Img")
                        send_btn = gr.Button("Send to Img2Img", elem_id="aqe_send_btn")
                        # ─── TEMP: Test sending iframe image + first mask into Inpaint Upload ───
                        test_send_btn = gr.Button("Send to Inpaint Upload")


                        base_image = gr.Image(
                            label="Base Image for Batching",
                            source="upload",
                            type="filepath",
                            interactive=True,
                            elem_id="batch_base_image",
                            visible=False  # start hidden
                        )
                        base_note = gr.HTML(
                            "<em>Only required if Batch Count &gt; 1</em>",
                            visible=False
                        )

                        with gr.Row():
                            batch_count   = gr.Slider(
                                label="Batch Count", minimum=1, maximum=20, step=1, value=1,
                                elem_id="batch_slider"
                            )
                        start_process = gr.Button("Start Process", variant="primary", elem_id="aqe_start_btn")

                        test_generate_btn = gr.Button("Test Generate", elem_id="aqe_test_generate")

                        # in ui(), right after test_generate_btn
                        loop_masks_btn = gr.Button("Loop Masks", elem_id="aqe_loop_masks")


                        batch_count.change(
                            fn=lambda v: (gr.update(visible=(v>1)), gr.update(visible=(v>1))),
                            inputs=[batch_count],
                            outputs=[base_image, base_note]
                        )       
                        # Store references to update later
                        self.img2img_refs = {
                            "width":       my_width,
                            "height":      my_height,
                            "cfg":         my_cfg,
                            "denoising":   my_denoising,
                            "steps":       my_steps,
                            "sampler":     my_sampler,
                            "prompt":      my_prompt,
                            "neg_prompt":  my_negative_prompt,
                            "seed":        my_seed,
                            "checkpoint":  my_checkpoint,
                            "vae":         my_vae,
                            "controlnet":  my_controlnet,
                        }

                        gr.HTML(value="""
                        <style>
                            #aqe_send_btn,
                            #aqe_test_generate,
                            #aqe_loop_masks {
                            display: none !important;
                            }
                        </style>
                        """)

                        # Handle selection
                        def on_mask_change(mask_name):
                            if isinstance(mask_name, list):
                                mask_name = mask_name[0]
                            color = get_color_from_mask_name(mask_name)
                            html = (
                            f"<div style='width:20px;height:20px;"
                            f"background-color:{color};border:1px solid #888;'></div>"
                            )
                            p = self.per_mask_inputs.get(mask_name, {})
                            return [
                                # first the preview:
                                html,

                                # then the 12 “old” values:
                                p.get("prompt", ""),
                                p.get("negative_prompt", ""),
                                p.get("width", 512),
                                p.get("height", 512),
                                p.get("checkpoint", None),
                                p.get("vae", None),
                                p.get("seed", -1),
                                p.get("denoising_strength", 0.75),
                                p.get("steps", 20),
                                p.get("sampler", None),
                                p.get("cfg_scale", 7),
                                p.get("controlnet", False),

                                # now the 3 new ones:
                                p.get("full_res", "Whole picture"),
                                p.get("mask_padding", 0),
                                p.get("mask_blur", 0),

                                # extras last
                                p.get("extras", ""),
                            ]
                                                
                        self.per_mask_inputs = {}

                        # Hook up dropdown to preview and params

                        mask_dropdown.change(
                            fn=on_mask_change,
                            inputs=[mask_dropdown],
                            outputs=[
                            color_preview,
                            my_prompt, my_negative_prompt, my_width, my_height,
                            my_checkpoint, my_vae, my_seed, my_denoising,
                            my_steps, my_sampler, my_cfg, my_controlnet,
                            my_full_res, my_mask_padding, my_mask_blur,
                            my_extras,
                            ]
                        )
                        # Hidden HTML to store the mask list as JSON
                        mask_list_html = gr.HTML(
                            value=json.dumps(get_mask_dropdown_choices()),
                            visible=False,
                            elem_id="mask_list_json"
                        )

                        import_btn.click(
                        fn=None, inputs=[],
                        outputs=[
                            my_prompt, my_negative_prompt, my_width, my_height,
                            my_checkpoint, my_vae, my_seed, my_denoising,
                            my_steps, my_sampler, my_cfg, my_controlnet,
                            my_full_res, my_mask_padding, my_mask_blur, my_extras
                        ],
                        _js="getImg2ImgToMask"
                        )

                        send_btn.click(
                            fn=None,
                            inputs=[
                                my_prompt, my_negative_prompt, my_width, my_height,
                                my_checkpoint, my_vae, my_seed, my_denoising,
                                my_steps, my_sampler, my_cfg, my_controlnet,
                                # ─── new ones here ───
                                my_full_res, my_mask_padding, my_mask_blur
                            ],
                            outputs=[],
                            _js="updateMaskToImg2Img"
                        )



                        test_send_btn.click(
                            fn=None,
                            inputs=[mask_dropdown],
                            outputs=[],
                            _js="sendImageAndMask",
                            show_progress=False
                        )


                        # Inputs used for saving/loading (now 16 items, to match store_fields)
                        input_fields = [
                            my_prompt, my_negative_prompt, my_width, my_height,
                            my_checkpoint, my_vae, my_seed, my_denoising,
                            my_steps, my_sampler, my_cfg, my_controlnet,

                            # ─── include the 3 new inpaint controls ───
                            my_full_res,
                            my_mask_padding,
                            my_mask_blur,

                            # extras always last
                            my_extras,
                        ]

                        save_selected.click(
                            fn=self._save_selected,
                            inputs=[mask_dropdown] + input_fields,
                            outputs=[]
                        )


                        save_all.click(
                            fn=self._save_all,
                            inputs=[],    # no need to pass anything
                            outputs=[]
                        )


                        load_button.click(
                            fn=self.load_and_refresh,
                            inputs=[mask_dropdown],
                            outputs=[
                                color_preview,
                                my_prompt, my_negative_prompt, my_width, my_height,
                                my_checkpoint, my_vae, my_seed, my_denoising,
                                my_steps, my_sampler, my_cfg, my_controlnet,

                                # refresh the 3 new ones too:
                                my_full_res, my_mask_padding, my_mask_blur,

                                my_extras
                            ]
                        )

                        apply_to_others_button.click(
                            fn=self.apply_to_all_and_refresh,
                            inputs=[mask_dropdown] + input_fields,
                            outputs=[
                                color_preview,
                                my_prompt, my_negative_prompt, my_width, my_height,
                                my_checkpoint, my_vae, my_seed, my_denoising,
                                my_steps, my_sampler, my_cfg, my_controlnet, my_extras
                            ]
                        )

                        refresh_btn.click(
                            fn=refresh_masks_and_init,
                            inputs=[],
                            outputs=[mask_dropdown, mask_list_html]
                        )

                        start_process.click(
                            fn=None, inputs=[], outputs=[],
                            _js="() => startProcess()"
                        )

                        test_generate_btn.click(
                            fn=None,
                            inputs=[],
                            outputs=[],
                            _js="() => testGenerate()"
                        )

                        loop_masks_btn.click(
                            fn=None,
                            inputs=[],
                            outputs=[],
                            _js="() => loopMasks()"
                        )


        return [
            my_extras,
            base_image,    # your new gr.Image
            base_note,
            batch_count,   # your new gr.Slider
            start_process, # your Start Process button
        ]




    
    def detect_masks(self, image, threshold):
        """
        Detect different colored masks in the image.
        
        Args:
            image: PIL Image with painted masks
            threshold: Color similarity threshold
            
        Returns:
            List of mask choices and task list HTML
        """
        if image is None:
            return [], "No image provided"
        
        # Detect masks using the mask detector
        self.masks = self.mask_detector.detect_masks(image, threshold)
        
        # Create mask choices for dropdown
        mask_choices = [f"Mask {mask_info.id+1}: {mask_info.color_name}" for mask_info in self.masks]
        
        # Create HTML for task list
        task_html = "<div style='max-height: 300px; overflow-y: auto;'>"
        task_html += "<h3>Detected Masks</h3>"
        task_html += "<ul>"
        
        for mask_info in self.masks:
            color_hex = "#{:02x}{:02x}{:02x}".format(mask_info.color[0], mask_info.color[1], mask_info.color[2])
            task_html += f"<li style='margin-bottom: 10px;'>"
            task_html += f"<div style='display: flex; align-items: center;'>"
            task_html += f"<div style='display: inline-block; width: 20px; height: 20px; background-color: {color_hex}; margin-right: 10px;'></div>"
            task_html += f"<strong>Mask {mask_info.id+1}: {mask_info.color_name}</strong> ({mask_info.area_percentage:.1f}% of image)"
            task_html += f"</div>"
            task_html += "</li>"
        
        task_html += "</ul></div>"
        
        # Initialize parameters for each mask
        self.parameters = [{} for _ in range(len(self.masks))]
        
        return mask_choices, task_html

    def _save_selected(self, mask_name, *vals):
        """
        Store & write out only the currently-selected mask’s params,
        preserving any other masks already in mask_parameters.json.
        """
        # 1) update our in-memory dict
        self.store_fields(mask_name, *vals)

        # 2) load existing file (if any), update one entry, write back
        file_path = os.path.join(scripts_dir, "mask_parameters.json")
        try:
            with open(file_path, "r") as f:
                all_data = json.load(f)
        except FileNotFoundError:
            all_data = {}

        # overwrite just this mask
        all_data[mask_name] = self.per_mask_inputs[mask_name]

        with open(file_path, "w") as f:
            json.dump(all_data, f, indent=4)

        print(f"[SAVE SELECTED] updated parameters for {mask_name} in mask_parameters.json")


    def _save_all(self, *args):
        """
        Write out the entire dict (every mask) to disk.
        """
        self.save_parameters_to_file()
        print("[SAVE ALL] wrote all masks → mask_parameters.json")


    def load_mask_parameters(self, mask_selector):
        if not mask_selector or not self.masks:
            return [""] * 13

        if isinstance(mask_selector, list):
            mask_selector = mask_selector[0]

        mask_id = int(mask_selector.split(":")[0].replace("Mask ", "")) - 1
        self.current_mask_id = mask_id

        mask_info = next((m for m in self.masks if m.id == mask_id), None)
        if not mask_info:
            return [""] * 13

        if not hasattr(mask_info, 'parameters') or not isinstance(mask_info.parameters, dict):
            mask_info.parameters = {}

        # Helper functions for safe type conversion
        def safe_int(val, default=0):
            try:
                return int(val)
            except (ValueError, TypeError):
                return default

        def safe_float(val, default=0.0):
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        def safe_bool(val):
            return str(val).lower() in ["true", "1", "yes"]

        return [
            mask_info.parameters.get("prompt", ""),
            mask_info.parameters.get("negative_prompt", ""),
            safe_int(mask_info.parameters.get("width", 512)),
            safe_int(mask_info.parameters.get("height", 512)),
            mask_info.parameters.get("checkpoint", None),
            mask_info.parameters.get("vae", None),
            safe_int(mask_info.parameters.get("seed", -1)),
            safe_float(mask_info.parameters.get("denoising_strength", 0.75)),
            safe_int(mask_info.parameters.get("steps", 20)),
            mask_info.parameters.get("sampler", None),
            safe_float(mask_info.parameters.get("cfg_scale", 7)),
            safe_bool(mask_info.parameters.get("controlnet", False)),
            mask_info.parameters.get("extras", "")
        ]


    def save_mask_parameters(self, mask_selector, prompt, negative_prompt, width, height, 
                            checkpoint, vae, seed, denoising_strength, steps, 
                            sampler, cfg_scale, controlnet, extras):
        if not mask_selector or not self.masks:
            return "No mask selected"

        mask_id = int(mask_selector.split(":")[0].replace("Mask ", "")) - 1
        mask_info = next((m for m in self.masks if m.id == mask_id), None)
        if not mask_info:
            return "Mask not found"

        # Ensure correct types
        try:
            width = int(width)
        except (ValueError, TypeError):
            width = 512

        try:
            height = int(height)
        except (ValueError, TypeError):
            height = 512

        try:
            seed = int(seed)
        except (ValueError, TypeError):
            seed = -1

        try:
            denoising_strength = float(denoising_strength)
        except (ValueError, TypeError):
            denoising_strength = 0.75

        try:
            steps = int(steps)
        except (ValueError, TypeError):
            steps = 20

        try:
            cfg_scale = float(cfg_scale)
        except (ValueError, TypeError):
            cfg_scale = 7.0

        controlnet = str(controlnet).lower() in ["true", "1", "yes"]

        mask_info.parameters = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "checkpoint": checkpoint,
            "vae": vae,
            "seed": seed,
            "denoising_strength": denoising_strength,
            "steps": steps,
            "sampler": sampler,
            "cfg_scale": cfg_scale,
            "controlnet": controlnet,
            "extras": extras
        }

        return self.update_task_list_html()

    
    def apply_parameters_to_all_masks(self, prompt, negative_prompt, width, height, 
                                    checkpoint, vae, seed, denoising_strength, steps, 
                                    sampler, cfg_scale, controlnet, extras):
        """
        Apply the current parameters to all masks.
        
        Args:
            prompt, negative_prompt, etc.: Parameter values to apply
            
        Returns:
            Updated task list HTML
        """
        if not self.masks:
            return "No masks detected"
        
        # Create parameter dictionary
        params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "checkpoint": checkpoint,
            "vae": vae,
            "seed": seed,
            "denoising_strength": denoising_strength,
            "steps": steps,
            "sampler": sampler,
            "cfg_scale": cfg_scale,
            "controlnet": controlnet,
            "extras": extras
        }
        
        # Apply parameters to all masks
        for mask_info in self.masks:
            mask_info.parameters = params.copy()
        
        # Update task list HTML
        return self.update_task_list_html()
    
    def update_task_list_html(self):
        """
        Generate HTML for the task list with current parameters.
        
        Returns:
            HTML string
        """
        task_html = "<div style='max-height: 300px; overflow-y: auto;'>"
        task_html += "<h3>Detected Masks and Parameters</h3>"
        task_html += "<ul>"
        
        for mask_info in self.masks:
            color_hex = "#{:02x}{:02x}{:02x}".format(mask_info.color[0], mask_info.color[1], mask_info.color[2])
            task_html += f"<li style='margin-bottom: 15px; padding: 10px; background-color: #2c2c2c; border-radius: 4px;'>"
            task_html += f"<div style='display: flex; align-items: center; margin-bottom: 5px;'>"
            task_html += f"<div style='display: inline-block; width: 20px; height: 20px; background-color: {color_hex}; margin-right: 10px; border-radius: 3px;'></div>"
            task_html += f"<strong>Mask {mask_info.id+1}: {mask_info.color_name}</strong> ({mask_info.area_percentage:.1f}% of image)"
            task_html += f"</div>"
            
            # Add parameter summary
            if mask_info.parameters:
                task_html += f"<div style='margin-left: 30px; font-size: 0.9em;'>"
                task_html += f"<div><strong>Prompt:</strong> {mask_info.parameters.get('prompt', '')[:50]}{'...' if len(mask_info.parameters.get('prompt', '')) > 50 else ''}</div>"
                task_html += f"<div><strong>Steps:</strong> {mask_info.parameters.get('steps', 20)} | "
                task_html += f"<strong>Denoising:</strong> {mask_info.parameters.get('denoising_strength', 0.75)} | "
                task_html += f"<strong>CFG:</strong> {mask_info.parameters.get('cfg_scale', 7)}</div>"
                task_html += f"</div>"
            else:
                task_html += f"<div style='margin-left: 30px; font-size: 0.9em; color: #aaa;'>No parameters set</div>"
            
            task_html += "</li>"
        
        task_html += "</ul></div>"
        return task_html


    def start_processing(self, image, threshold, task_list):
        """
        Start processing masks sequentially.
        
        Args:
            image: PIL Image with painted masks
            threshold: Color similarity threshold
            task_list: Task list HTML
            
        Returns:
            Gallery of results
        """
        if image is None or not self.masks:
            return []
        
        # This is a preview function that will show what's going to happen
        # The actual processing happens in the process() method
        
        # Create a preview of what will be processed
        preview_images = []
        
        # Add original image
        preview_images.append(image)
        
        # Add mask previews
        for mask_info in self.masks:
            # Create a colored overlay of the mask on the image
            overlay = image.copy()
            mask_array = np.array(mask_info.mask)
            mask_indices = np.where(mask_array > 128)
            
            # Create a colored version of the image with the mask highlighted
            overlay_array = np.array(overlay)
            color = mask_info.color
            
            # Apply a semi-transparent color overlay
            for y, x in zip(mask_indices[0], mask_indices[1]):
                if y < overlay_array.shape[0] and x < overlay_array.shape[1]:
                    overlay_array[y, x, 0] = int(overlay_array[y, x, 0] * 0.5 + color[0] * 0.5)
                    overlay_array[y, x, 1] = int(overlay_array[y, x, 1] * 0.5 + color[1] * 0.5)
                    overlay_array[y, x, 2] = int(overlay_array[y, x, 2] * 0.5 + color[2] * 0.5)
            
            preview_images.append(Image.fromarray(overlay_array))
        
        return preview_images
    
    def process(self, p, *args):
        """
        Process the image with detected masks.
        This is called by the webui when generating images.

        Args:
            p: Processing object
            *args: Arguments from UI components (enabled, extras)
        Returns:
            Processed object
        """
        # Extract arguments
        extras = args[1] if len(args) > 0 else ""

        # If disabled or wrong processor type, bail out
        if not isinstance(p, StableDiffusionProcessingImg2Img):
            return p

        # Parse and apply any override settings from the extras textbox
        if extras:
            overrides = self._parse_extras(extras)
            for key, val in overrides.items():
                # Img2Img parameters first
                if hasattr(p, key):
                    setattr(p, key, val)
                    print(f"[OVR] Img2Img override: {key} = {val}")
                # Then global WebUI options
                elif hasattr(shared.opts, key):
                    setattr(shared.opts, key, val)
                    print(f"[OVR] WebUI override: {key} = {val}")
                else:
                    print(f"[OVR] Unknown override key: {key}")

        # Ensure we actually have masks
        if not self.masks:
            return p

        # Store original parameters for later restoration
        original_prompt         = p.prompt
        original_negative_prompt= p.negative_prompt
        original_width          = p.width
        original_height         = p.height
        original_steps          = p.steps
        original_cfg_scale      = p.cfg_scale
        original_sampler_name   = p.sampler_name
        original_seed           = p.seed

        # Grab the input image
        if not p.init_images or len(p.init_images) == 0:
            return p
        initial_image = p.init_images[0]
        # ── Ensure every mask is exactly the same size as the input ─────────────
        from PIL import Image
        target_size = initial_image.size
        for mask_info in self.masks:
            if mask_info.mask.size != target_size:
                mask_info.mask = mask_info.mask.resize(target_size, resample=Image.NEAREST)

        # Run your per-mask processing
        final_image, intermediate_results = (
            self.sequential_inpainter.process_masks(p, self.masks, initial_image)
        )

        # Restore the user’s original settings
        p.prompt        = original_prompt
        p.negative_prompt = original_negative_prompt
        p.width         = original_width
        p.height        = original_height
        p.steps         = original_steps
        p.cfg_scale     = original_cfg_scale
        p.sampler_name  = original_sampler_name
        p.seed          = original_seed

        # Replace the output and zero-out further denoising
        p.init_images       = [final_image]
        p.denoising_strength= 0

        # Save results for UI display
        self.task_processor.results = intermediate_results

        return p

# Register the script

from modules import script_callbacks
from modules import shared
from fastapi import Request
from fastapi.responses import JSONResponse


# ⬇️ Place this AFTER the class, at the bottom of the file

def save_masks_to_folder(masks):
    os.makedirs(TEMP_MASK_FOLDER, exist_ok=True)
    saved_files = []

    for mask in masks:
        filename = mask.get("filename", "unnamed.png")
        data = mask.get("data", "")

        if data.startswith("data:image/png;base64,"):
            data = data.split(",")[1]

        image_data = base64.b64decode(data)
        filepath = os.path.join(TEMP_MASK_FOLDER, filename)
        with open(filepath, "wb") as f:
            f.write(image_data)
        saved_files.append(filepath)

    return f"{len(saved_files)} masks saved to {TEMP_MASK_FOLDER}"


def save_masks_handler(masks):
    return save_masks_to_folder(masks)


def list_temp_masks():
    return [f for f in os.listdir(TEMP_MASK_FOLDER) if f.endswith(".png")]


def load_masks_from_temp(self):
    """
    Detect masks from images saved in the temp folder and refresh the parameter list.
    Returns updated dropdown choices and HTML summary.
    """
    from PIL import Image

    # List all PNG files in temp
    mask_files = [f for f in os.listdir(TEMP_MASK_FOLDER) if f.lower().endswith(".png")]

    if not mask_files:
        return [], "No saved masks found in temp folder."

    loaded_masks = []

    for i, fname in enumerate(mask_files):
        path = os.path.join(TEMP_MASK_FOLDER, fname)
        try:
            image = Image.open(path).convert("RGBA")
            masks = self.mask_detector.detect_masks(image, threshold=25)  # 👈 Use whatever threshold you use for color separation
            loaded_masks.extend(masks)
        except Exception as e:
            print(f"Failed to load mask {fname}: {e}")

    # Reassign IDs so they're unique and consecutive
    for idx, m in enumerate(loaded_masks):
        m.id = idx

    self.masks = loaded_masks
    self.parameters = [{} for _ in range(len(loaded_masks))]

    # Dropdown and task list
    choices = [f"Mask {m.id+1}: {m.color_name}" for m in loaded_masks]
    html = self.update_task_list_html()
    return choices, html



def setup_custom_routes(app):
    @app.post("/masked-scheduler/sync_masks_to_temp")
    async def save_mask_to_temp(request: Request):
        data = await request.json()
        filename = data.get("filename", "unnamed.png")
        image_data = data.get("data", "")

        if image_data.startswith("data:image/png;base64,"):
            image_data = image_data.split(",")[1]

        filepath = os.path.join(TEMP_MASK_FOLDER, filename)

        try:
            with open(filepath, "wb") as f:
                f.write(base64.b64decode(image_data))
            return JSONResponse({"status": "ok", "saved_to": filepath})
        except Exception as e:
            return JSONResponse({"status": "error", "message": str(e)})

    @app.post("/masked_scheduler/sync_masks_to_temp")
    async def sync_masks_to_temp(request: Request):
        try:
            data = await request.json()
            masks = data.get("masks", [])
            print(f"[DEBUG] Received {len(masks)} masks from frontend")

            os.makedirs(TEMP_MASK_FOLDER, exist_ok=True)
            existing_files = set(os.listdir(TEMP_MASK_FOLDER))
            print(f"[DEBUG] Before sync, temp folder contains: {existing_files}")

            updated_files = set()

            # Save all provided masks
            for i, mask in enumerate(masks, start=1):
                filename = mask.get("filename", f"unnamed_{i}.png")
                base64data = mask.get("data", "")
                print(f"[DEBUG] Processing mask #{i}: filename={filename}, data length={len(base64data)}")

                if base64data.startswith("data:image/png;base64,"):
                    base64data = base64data.split(",", 1)[1]

                filepath = os.path.join(TEMP_MASK_FOLDER, filename)
                try:
                    with open(filepath, "wb") as f:
                        f.write(base64.b64decode(base64data))
                    updated_files.add(filename)
                    print(f"[DEBUG] Saved {filename} → {filepath}")
                except Exception as e:
                    print(f"[ERROR] Failed to write {filename}: {e}")

            # Remove any files that are no longer part of the updated set
            removed = []
            for fname in existing_files - updated_files:
                try:
                    os.remove(os.path.join(TEMP_MASK_FOLDER, fname))
                    removed.append(fname)
                    print(f"[DEBUG] Removed stale file: {fname}")
                except Exception as e:
                    print(f"[ERROR] Failed to remove {fname}: {e}")

            return JSONResponse({
                "status": "success",
                "received": len(masks),
                "saved": list(updated_files),
                "removed": removed,
                "temp_folder": TEMP_MASK_FOLDER,
                "existing_before": list(existing_files),
            })
        except Exception as e:
            print(f"[ERROR] sync_masks_to_temp crashed: {e}")
            return JSONResponse({
                "status": "error",
                "message": str(e)
            }, status_code=500)

    @app.post("/save_project")
    async def save_project(request: Request):
        data = await request.json()
        name = data.get("name", "untitled")
        background_data = data.get("background", "")
        mask_data = data.get("maskLayer", "")

        folder = os.path.join(SAVED_PROJECTS_FOLDER, name)
        os.makedirs(folder, exist_ok=True)

        def save_image(data_url, filename):
            if data_url.startswith("data:image/png;base64,"):
                data_url = data_url.split(",")[1]
            with open(os.path.join(folder, filename), "wb") as f:
                f.write(base64.b64decode(data_url))

        save_image(background_data, "background.png")
        save_image(mask_data, "mask_layer.png")

        return JSONResponse({"status": "ok", "project": name})


    @app.get("/load_project_list")
    async def load_project_list():
        projects = [d for d in os.listdir(SAVED_PROJECTS_FOLDER) if os.path.isdir(os.path.join(SAVED_PROJECTS_FOLDER, d))]
        return JSONResponse(projects)


    @app.get("/load_project")
    async def load_project(name: str):
        folder = os.path.join(SAVED_PROJECTS_FOLDER, name)
        bg_path = os.path.join(folder, "background.png")
        mask_path = os.path.join(folder, "mask_layer.png")

        def encode_image(path):
            if not os.path.exists(path):
                return ""
            with open(path, "rb") as f:
                return "data:image/png;base64," + base64.b64encode(f.read()).decode()

        return JSONResponse({
            "background": encode_image(bg_path),
            "maskLayer": encode_image(mask_path)
        })

    @app.get("/get_mask")
    async def get_mask(name: str):
        """
        Serve a mask PNG from the TEMP_MASK_FOLDER by filename.
        Example: GET /get_mask?name=mask_ff0000.png
        """
        # sanitize filename
        safe_name = os.path.basename(name)
        path = os.path.join(TEMP_MASK_FOLDER, safe_name)
        if not os.path.exists(path):
            return JSONResponse({"error":"not found"}, status_code=404)
        return FileResponse(path, media_type="image/png")
   

def on_app_ready(demo, app):
    setup_custom_routes(app)

script_callbacks.on_app_started(on_app_ready)

# Register the script
script = MaskSchedulerScript()




