import argparse
import json
import os
import random
import re
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, BitsAndBytesConfig

from model.PixelLM import PixelLMForCausalLM
from model.llava import conversation as conversation_lib
from utils.dataset import collate_fn
from utils.earth_reason_dataset import EarthReasonValDataset
from utils.lasers_dataset import LaSeRSValDataset
from utils.liss4_reason_dataset import LISS4ReasonValDataset
from utils.refsegrs_dataset import RefSegRSValDataset
from utils.risbench_dataset import RISBenchValDataset, _cache_pil_image
from utils.rrsisd_dataset import RRSISDValDataset
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IMAGE_TOKEN_INDEX,
)

DATASET_CATEGORIES = {
    "LaSeRS": [
        "airplane", "airport", "airport runway", "bare land",
        "baseball diamond", "baseball field", "basketball court", "beach",
        "bridge", "bridge road", "building", "bushes", "canal", "chimney",
        "cooling tower", "dam", "expressway service area",
        "expressway toll station", "farmland", "football field", "golf field",
        "grass", "green strip", "greenhouse", "ground track field", "harbor",
        "helicopter", "helipad", "intersection", "jet bridge", "lake",
        "large vehicle", "overpass", "parking lot", "path", "paved road",
        "paved square", "plane", "playground", "railway", "river", "road",
        "roundabout", "sea", "ship", "slide", "small car", "small vehicle",
        "soccer ball field", "solar panel", "sports field", "stadium",
        "storage tank", "substation", "swimming pool", "tennis court",
        "terminal", "train station", "tree", "unimproved road", "vehicle",
        "volleyball court", "water", "white smoke", "windmill",
        "B1-B boomer", "a220", "a321", "a330", "a350", "arj21",
        "boeing737", "boeing747", "boeing777", "boeing787", "bus", "c919",
        "cargo truck", "container crane", "dry cargo ship",
        "dockside warehouse", "dump truck", "driveway", "engineering ship",
        "excavator", "fishing boat", "hangar", "liquid cargo ship",
        "motorboat", "passenger ship", "tractor", "trailer",
        "truck tractor", "tugboat", "van", "warship",
        "airplane engine", "bleachers", "bow of ship", "cargo hold",
        "center circle", "center line", "center service line",
        "cooling tower shell", "cooling tower top opening", "downstream",
        "football net", "fuselage", "horizontal stabilizer",
        "industrial pipeline", "net",
        "no man's land of tennis court", "riverbank", "service box",
        "shipping container", "stern of ship", "tennis net",
        "three-point line", "upstream", "wake", "wing", "zebra crossing",
    ],
    "RefSegRS": [
        "road", "vehicle", "car", "van", "building", "truck", "trailer",
        "bus", "road marking", "bikeway", "sidewalk", "tree",
        "low vegetation", "impervious surface", "light weight vehicles", "light weight vehicle",
    ],
    "RRSISD": [
        "airplane", "airport", "golf field", "expressway service area",
        "baseball field", "stadium", "ground track field", "storage tank",
        "basketball court", "chimney", "tennis court", "overpass",
        "train station", "ship", "express toll station", "dam", "harbor",
        "bridge", "vehicle", "windmill",
    ],
    "RISBench": [
        "expressive service area", "expressive toll station",
        "ground track field", "basketball court", "container crane",
        "roundabout", "windmill", "overpass", "stadium", "bridge",
        "soccer ball field", "baseball diamond", "train station",
        "golf field", "airport", "harbor", "dam", "ship", "helipad",
        "vehicle", "chimney", "airplane", "helicopter", "tennis court",
        "storage tank", "swimming pool",
    ],
    "EarthReason": [
        "storage tank", "bridge", "intersection", "tennis court",
        "baseball field", "substation", "pier", "viaduct", "wind turbine",
        "church", "airport runway", "swimming pool", "lake",
        "airport helipad", "dam", "railway", "basketball court", "beach",
        "greenhouse", "roundabout", "solar power plant",
        "ground track field", "wateraste plant", "river", "train station",
        "stadium", "island", "factory",
    ],
    "LISS4Reason": [
        "built", "water", "crops", "trees", "grass", "bare",
        "flooded vegetation", "shrub", "snow", "clouds",
    ],
}

COLOR_PRESETS = {
    "red": (0.86, 0.15, 0.15),
    "crimson": (0.75, 0.07, 0.24),
    "green": (0.09, 0.64, 0.29),
    "lime": (0.40, 0.64, 0.05),
    "blue": (0.15, 0.39, 0.92),
    "cyan": (0.03, 0.57, 0.70),
    "teal": (0.05, 0.58, 0.53),
    "yellow": (0.95, 0.85, 0.0),
    "amber": (0.85, 0.46, 0.02),
    "gold": (0.90, 0.72, 0.0),
    "orange": (0.92, 0.35, 0.05),
    "purple": (0.58, 0.20, 0.92),
    "violet": (0.49, 0.23, 0.93),
    "magenta": (0.75, 0.15, 0.83),
    "rose": (0.88, 0.11, 0.28),
    "coral": (0.96, 0.25, 0.37),
    "white": (1.0, 1.0, 1.0),
}

VAL_DATASET_CLASSES = {
    "LaSeRS": LaSeRSValDataset,
    "EarthReason": EarthReasonValDataset,
    "RefSegRS": RefSegRSValDataset,
    "RRSISD": RRSISDValDataset,
    "RISBench": RISBenchValDataset,
    "LISS4Reason": LISS4ReasonValDataset,
}


def parse_color(color_spec):
    if isinstance(color_spec, (tuple, list)):
        c = [float(x) for x in color_spec[:3]]
        if any(x > 1.0 for x in c):
            return tuple(x / 255.0 for x in c)
        return tuple(c)

    spec = str(color_spec).strip()
    spec_lower = spec.lower()
    if spec_lower in COLOR_PRESETS:
        return COLOR_PRESETS[spec_lower]

    if spec.startswith("#"):
        spec = spec[1:]
    if len(spec) == 6 and all(c in "0123456789abcdefABCDEF" for c in spec):
        r = int(spec[0:2], 16) / 255.0
        g = int(spec[2:4], 16) / 255.0
        b = int(spec[4:6], 16) / 255.0
        return (r, g, b)

    tokens = [t.strip() for t in re.split(r"[, \t]+", spec) if t.strip()]
    if len(tokens) >= 3:
        try:
            vals = [float(tokens[i]) for i in range(3)]
            if any(v > 1.0 for v in vals):
                return tuple(v / 255.0 for v in vals)
            return tuple(vals)
        except ValueError:
            pass

    print(f"WARNING: Could not parse color '{color_spec}'. Falling back to red (0.86, 0.15, 0.15).")
    return COLOR_PRESETS["red"]


def extract_category(instruction, dataset_type, fallback_text=None):
    cats = DATASET_CATEGORIES.get(dataset_type, [])
    full_text = (instruction + " " + (fallback_text or "")).lower()

    sorted_cats = sorted(cats, key=len, reverse=True)
    for cat in sorted_cats:
        if cat.lower() in full_text:
            return cat

    return "target"


def overlay_mask_on_image(image_rgb, mask_binary, color_rgb, alpha=0.5, contour_width=2, halo=False):
    h, w = image_rgb.shape[:2]
    mask = mask_binary.astype(np.uint8)
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    color_uint8 = np.array(
        [int(color_rgb[0] * 255), int(color_rgb[1] * 255), int(color_rgb[2] * 255)],
        dtype=np.uint8,
    )

    overlay = image_rgb.copy()
    overlay[mask == 1] = color_uint8
    blended = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)

    if contour_width > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if halo:
            cv2.drawContours(blended, contours, -1, (0, 0, 0), contour_width + 2)
        cv2.drawContours(blended, contours, -1, color_uint8.tolist(), contour_width)

    return blended


def _get_qa_lasers(dataset, idx):
    image_path, info = dataset.samples[idx]
    question = info["description"]
    answer = info.get("answer", "Sure, it is [SEG].")
    return question, answer, image_path, question


def _get_qa_refsegrs(dataset, idx):
    image_path, _, phrase = dataset.samples[idx]
    category = extract_category(phrase, "RefSegRS")
    if category and category != "target":
        question = f"Can you segment {category}?"
    else:
        clean_phrase = phrase.rstrip(".?")
        question = f"Can you segment {clean_phrase}?"
    answer = "Sure, it is [SEG]."
    return question, answer, image_path, phrase


def _get_qa_rrsisd(dataset, idx):
    _, image_path, sentences = dataset.entries[idx]
    question = sentences[0]
    answer = "Sure, it is [SEG]."
    return question, answer, image_path, question


def _get_qa_risbench(dataset, idx):
    sample = dataset.risbench[idx]
    question = sample["phrase"]
    answer = "Sure, it is [SEG]."
    img_pil = sample["image"]
    if img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB")
    image_path = _cache_pil_image(img_pil, dataset._img_cache_dir, idx)
    return question, answer, image_path, question


def _get_qa_qa_json(dataset, idx):
    image_path = dataset.images[idx]
    qa_path = dataset.qas[idx]
    with open(qa_path, "r", encoding="utf-8") as f:
        qas = json.load(f)
    questions_pool = qas.get("questions", [])
    question = questions_pool[0] if questions_pool else "What is the target region in this image?"
    answers_pool = qas.get("answer", [])
    if answers_pool:
        answer = f"Sure, it is [SEG]. \n{answers_pool[0]}"
    else:
        answer = "There is no target object in the image."
    return question, answer, image_path, question


QA_EXTRACTORS = {
    "LaSeRS": _get_qa_lasers,
    "RefSegRS": _get_qa_refsegrs,
    "RRSISD": _get_qa_rrsisd,
    "RISBench": _get_qa_risbench,
    "EarthReason": _get_qa_qa_json,
    "LISS4Reason": _get_qa_qa_json,
}


def load_original_image(image_path):
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is not None:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    try:
        pil_img = Image.open(image_path).convert("RGB")
        return np.array(pil_img, dtype=np.uint8)
    except Exception:
        raise FileNotFoundError(f"Cannot read image: {image_path}")


def sanitize_filename(name):
    clean = re.sub(r"[^\w\-_\.]", "_", str(name).strip())
    return clean[:60] if clean else "sample"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Dump PixelLM visualization into separate folders (ground_truth, Image, pred_mask) and QA JSON."
    )
    p.add_argument(
        "--version", type=str, required=True,
        help="Path to merged PixelLM HF model, or base LLaVA model when used with --weight.",
    )
    p.add_argument(
        "--weight", type=str, default="",
        help="Optional trained checkpoint (.bin/.pth or DeepSpeed checkpoint directory) when --version is base LLaVA.",
    )
    p.add_argument(
        "--vision_pretrained", type=str, default="PATH_TO_SAM_ViT-H",
        help="Path to SAM ViT-H checkpoint (used when loading unmerged weights without vision_tower_for_mask).",
    )
    p.add_argument(
        "--vision-tower", "--vision_tower", dest="vision_tower", type=str,
        default="openai/clip-vit-large-patch14",
        help="Path or HF ID of CLIP vision tower.",
    )
    p.add_argument(
        "--base_data_path", "--dataset_dir", dest="dataset_dir", type=str, required=True,
        help="Root directory containing the datasets.",
    )
    p.add_argument(
        "--dataset_type", type=str, required=True,
        choices=["LaSeRS", "EarthReason", "RefSegRS", "RRSISD", "RISBench", "LISS4Reason"],
        help="Which dataset to visualize.",
    )
    p.add_argument(
        "--data_split", type=str, default="test",
        help="Dataset split: train / val / test (default: test).",
    )
    p.add_argument(
        "--num_samples", type=int, default=None,
        help="Number of samples to visualize. If omitted the script will ask interactively.",
    )
    p.add_argument(
        "--output_dir", type=str, default="output/visualizations_folder",
        help="Output root folder where ground_truth/, Image/, pred_mask/ and qa JSON will be created.",
    )
    p.add_argument(
        "--color", type=str, default="red",
        help="Single color used for both GT and Pred mask overlays.",
    )
    p.add_argument(
        "--overlay_alpha", type=float, default=0.45,
        help="Mask overlay opacity (0.0 = transparent, 1.0 = solid). Default: 0.45.",
    )
    p.add_argument(
        "--contour_width", type=int, default=2,
        help="Width of boundary contours drawn around masks (0 for no contour). Default: 2.",
    )
    p.add_argument(
        "--halo", action="store_true",
        help="Add a thin black halo outline around contours for high-contrast border definition.",
    )
    p.add_argument(
        "--save_binary_mask", action="store_true",
        help="Also export raw binary mask PNGs (0/255) into binary_gt/ and binary_pred/ subfolders.",
    )
    p.add_argument(
        "--precision", type=str, default="fp32",
        choices=["fp32", "bf16", "fp16"],
        help="Precision for inference (default: fp32, matching LISS4-R1 PixelLM training).",
    )
    p.add_argument("--image_size", default=1024, type=int, help="SAM input image size.")
    p.add_argument("--model_max_length", default=512, type=int)
    p.add_argument("--out_dim", default=256, type=int)
    p.add_argument("--seg_token_num", default=3, type=int)
    p.add_argument("--image_feature_scale_num", default=2, type=int)
    p.add_argument("--preprocessor_config", default="./configs/preprocessor_448.json", type=str)
    p.add_argument("--resize_vision_tower", action="store_true", default=True)
    p.add_argument("--no_resize_vision_tower", dest="resize_vision_tower", action="store_false")
    p.add_argument("--resize_vision_tower_size", default=448, type=int)
    p.add_argument("--vision_tower_for_mask", action="store_true", default=True)
    p.add_argument("--no_vision_tower_for_mask", dest="vision_tower_for_mask", action="store_false")
    p.add_argument("--pad_train_clip_images", action="store_true", default=True)
    p.add_argument("--no_pad_train_clip_images", dest="pad_train_clip_images", action="store_false")
    p.add_argument("--masks_process_with_clip", action="store_true", default=False)
    p.add_argument("--separate_mm_projector", action="store_true", default=True)
    p.add_argument("--no_separate_mm_projector", dest="separate_mm_projector", action="store_false")
    p.add_argument("--use_mm_start_end", action="store_true", default=True)
    p.add_argument("--no_use_mm_start_end", dest="use_mm_start_end", action="store_false")
    p.add_argument("--lora_r", default=8, type=int)
    p.add_argument("--lora_alpha", default=16, type=int)
    p.add_argument("--lora_dropout", default=0.05, type=float)
    p.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    p.add_argument("--load_in_8bit", action="store_true", default=False)
    p.add_argument("--load_in_4bit", action="store_true", default=False)
    p.add_argument(
        "--conv_type", default="llava_v1", type=str,
        choices=["llava_v1", "llava_llama_2"],
    )
    p.add_argument(
        "--max_new_tokens", type=int, default=128,
        help="Max tokens to generate when --use_llm_response is enabled.",
    )
    p.add_argument(
        "--use_llm_response", action="store_true", default=True,
        help="Generate response text using the model's LLM (default: True).",
    )
    p.add_argument(
        "--no_llm_response", dest="use_llm_response", action="store_false",
        help="Disable LLM generation and directly use the dataset ground-truth answer.",
    )
    p.add_argument(
        "--classes", nargs="+", default=None,
        help="Optional list of class categories to filter by.",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible sample selection.",
    )
    return p.parse_args(argv)


def _resolve_preprocessor_config(preprocessor_config: str) -> str:
    if not preprocessor_config:
        return ""
    if os.path.exists(preprocessor_config):
        return preprocessor_config
    fallback = os.path.join(current_dir, preprocessor_config.lstrip("./"))
    if os.path.exists(fallback):
        return fallback
    return preprocessor_config


def _load_checkpoint_state_dict(weight_path: str):
    if os.path.isdir(weight_path):
        candidates = [
            os.path.join(weight_path, "pytorch_model.bin"),
            os.path.join(weight_path, "mp_rank_00_model_states.pt"),
        ]
        resolved = next((p for p in candidates if os.path.isfile(p)), None)
        if resolved is None:
            raise FileNotFoundError(
                f"No pytorch_model.bin or mp_rank_00_model_states.pt found in {weight_path}. "
                "For sharded ZeRO checkpoints, convert with zero_to_fp32.py first."
            )
        weight_path = resolved

    ckpt = torch.load(weight_path, map_location="cpu")
    if isinstance(ckpt, dict) and "module" in ckpt and isinstance(ckpt["module"], dict):
        return ckpt["module"]
    return ckpt


def _find_lora_linear_layers(model, lora_target_modules):
    cls = torch.nn.Linear
    excluded = [
        "visual_model",
        "vision_tower",
        "mm_projector",
        "text_hidden_fcs",
        "mask_decoder",
        "image_feature_neck",
        "prompt_encoder",
    ]
    lora_module_names = set()
    for name, module in model.named_modules():
        if (
            isinstance(module, cls)
            and all(x not in name for x in excluded)
            and any(x in name for x in lora_target_modules)
        ):
            lora_module_names.add(name)
    return sorted(list(lora_module_names))


def load_pixellm_model(args, device):
    tokenizer = AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    total_seg_tokens = args.seg_token_num * args.image_feature_scale_num
    if total_seg_tokens == 1:
        tokenizer.add_tokens("[SEG]")
        seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    else:
        new_tokens = [f"[SEG{i}]" for i in range(total_seg_tokens)]
        tokenizer.add_tokens(new_tokens)
        seg_token_idx = [
            tokenizer(token, add_special_tokens=False).input_ids[0]
            for token in new_tokens
        ]

    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )

    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half

    model_args = {
        "train_mask_decoder": True,
        "out_dim": args.out_dim,
        "seg_token_idx": seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
        "seg_token_num": args.seg_token_num,
        "local_rank": 0,
        "tokenizer": tokenizer,
        "pad_train_clip_images": args.pad_train_clip_images,
        "resize_vision_tower": args.resize_vision_tower,
        "resize_vision_tower_size": args.resize_vision_tower_size,
        "vision_tower_for_mask": args.vision_tower_for_mask,
        "separate_mm_projector": args.separate_mm_projector,
        "masks_process_with_clip": args.masks_process_with_clip,
        "image_feature_scale_num": args.image_feature_scale_num,
    }

    if args.load_in_4bit:
        model_args.update(
            {
                "torch_dtype": torch.half,
                "load_in_4bit": True,
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_skip_modules=["visual_model"],
                ),
            }
        )
    elif args.load_in_8bit:
        model_args.update(
            {
                "torch_dtype": torch.half,
                "quantization_config": BitsAndBytesConfig(
                    llm_int8_skip_modules=["visual_model"],
                    load_in_8bit=True,
                ),
            }
        )
    else:
        model_args["torch_dtype"] = torch_dtype

    model = PixelLMForCausalLM.from_pretrained(
        args.version, low_cpu_mem_usage=True, **model_args
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=device)

    if args.weight:
        model.get_model().initialize_pixellm_modules(model.get_model().config)
        if args.lora_r > 0:
            from peft import LoraConfig, get_peft_model

            lora_target_modules = _find_lora_linear_layers(
                model, args.lora_target_modules.split(",")
            )
            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=lora_target_modules,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)
        model.resize_token_embeddings(len(tokenizer))
        state_dict = _load_checkpoint_state_dict(args.weight)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        non_vt_missing = [k for k in missing if "vision_tower" not in k]
        if non_vt_missing or unexpected:
            print(
                f"WARNING: checkpoint load keys mismatch - "
                f"missing(non-vision_tower)={len(non_vt_missing)}, unexpected={len(unexpected)}"
            )
    else:
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))

    if not args.load_in_4bit and not args.load_in_8bit:
        model = model.to(dtype=torch_dtype, device=device)

    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=device)
    model.eval()
    return tokenizer, model, torch_dtype


def _cast_and_move_batch(input_dict, device, torch_dtype):
    out = {}
    for k, v in input_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=True)
        elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], torch.Tensor):
            out[k] = [ele.to(device=device, non_blocking=True) for ele in v]
        else:
            out[k] = v
    out["images"] = out["images"].to(dtype=torch_dtype)
    out["images_clip"] = out["images_clip"].to(dtype=torch_dtype)
    return out


@torch.no_grad()
def generate_llm_response(model, tokenizer, batch_gpu, max_new_tokens=128):
    try:
        input_ids = batch_gpu.get("input_ids")
        labels = batch_gpu.get("labels")
        if input_ids is None or labels is None:
            return None

        inp = input_ids[0]
        lbl = labels[0]
        non_ignored = (lbl != -100).nonzero()
        if len(non_ignored) > 0:
            prompt_len = int(non_ignored[0].item())
        else:
            prompt_len = len(inp)
        prompt_ids = inp[:prompt_len].unsqueeze(0)

        gen_ids = model.generate(
            images=batch_gpu["images_clip"],
            input_ids=prompt_ids,
            clip_resize_list=batch_gpu["clip_resize_list"],
            max_new_tokens=max_new_tokens,
            num_beams=1,
        )
        seq = gen_ids[0]
        if seq.shape[0] > prompt_ids.shape[1] and torch.equal(
            seq[: prompt_ids.shape[1]], prompt_ids[0]
        ):
            seq = seq[prompt_ids.shape[1] :]
        seq = seq[seq != IMAGE_TOKEN_INDEX]
        decoded = tokenizer.decode(seq, skip_special_tokens=False)
        if "ASSISTANT:" in decoded:
            decoded = decoded.split("ASSISTANT:")[-1]
        for tok in ("</s>", "<s>", "<unk>", "<pad>"):
            decoded = decoded.replace(tok, "")
        decoded = re.sub(r"\s+", " ", decoded).strip()
        if decoded:
            return decoded
    except Exception:
        pass
    return None


def main(argv=None):
    args = parse_args(argv)

    if args.num_samples is None:
        while True:
            try:
                n = int(input("How many samples to visualize? (e.g. 5, 10, 20): "))
                if n < 1:
                    raise ValueError
                args.num_samples = n
                break
            except ValueError:
                print("Please enter a positive integer.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    chosen_color_rgb = parse_color(args.color)
    print(f"Using overlay color: {args.color} -> RGB: {tuple(round(c, 3) for c in chosen_color_rgb)}")

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]

    print("\n---------- Loading PixelLM Model ----------")
    tokenizer, model, torch_dtype = load_pixellm_model(args, device)
    print("---------- Model Loaded ----------\n")

    preprocessor_config = _resolve_preprocessor_config(args.preprocessor_config)
    token_num = args.seg_token_num * args.image_feature_scale_num
    val_dataset_cls = VAL_DATASET_CLASSES[args.dataset_type]

    print(f"Loading dataset: {args.dataset_type} (split={args.data_split})")
    dataset = val_dataset_cls(
        args.dataset_dir,
        tokenizer,
        args.vision_tower,
        val_dataset=f"{args.dataset_type}|{args.data_split}",
        image_size=args.image_size,
        seg_token_num=token_num,
        pad_val_clip_images=args.pad_train_clip_images,
        masks_process_with_clip=args.masks_process_with_clip,
        preprocessor_config=preprocessor_config,
    )
    total = len(dataset)
    print(f"Dataset size: {total}")

    if args.num_samples > total:
        print(f"WARNING: requested {args.num_samples} samples but dataset only has {total}. Using all {total}.")
        args.num_samples = total

    qa_extractor = QA_EXTRACTORS[args.dataset_type]

    gt_dir = os.path.join(args.output_dir, "ground_truth")
    img_dir = os.path.join(args.output_dir, "Image")
    pred_dir = os.path.join(args.output_dir, "pred_mask")
    qa_dir = os.path.join(args.output_dir, "qa")

    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(qa_dir, exist_ok=True)

    if args.save_binary_mask:
        bin_gt_dir = os.path.join(args.output_dir, "binary_gt")
        bin_pred_dir = os.path.join(args.output_dir, "binary_pred")
        os.makedirs(bin_gt_dir, exist_ok=True)
        os.makedirs(bin_pred_dir, exist_ok=True)

    candidate_indices = list(range(total))
    random.shuffle(candidate_indices)

    target_classes = [c.lower().strip() for c in args.classes] if args.classes else None
    if target_classes:
        print(f"Filtering samples matching classes: {target_classes}")

    print(f"\nProcessing and saving {args.num_samples} samples into '{args.output_dir}' ...")

    all_qa_records = []
    saved_count = 0

    for idx in candidate_indices:
        if saved_count >= args.num_samples:
            break

        try:
            question, answer, image_path, raw_ref = qa_extractor(dataset, idx)
        except Exception as e:
            print(f"  [skip idx={idx}] Q/A extraction error: {e}")
            continue

        if target_classes:
            sample_text = f"{question} {answer} {raw_ref}".lower()
            detected_cat = extract_category(question, args.dataset_type, fallback_text=answer)
            matches = any(tc in sample_text or tc == detected_cat.lower() for tc in target_classes)
            if not matches:
                continue

        try:
            sample = dataset[idx]
            batch = collate_fn(
                [sample],
                tokenizer=tokenizer,
                conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end,
                local_rank=0,
            )
        except Exception as e:
            print(f"  [skip idx={idx}] Dataset/Collation error: {e}")
            continue

        with torch.no_grad():
            batch_gpu = _cast_and_move_batch(batch, device, torch_dtype)
            try:
                output_dict = model(**batch_gpu)
            except Exception as e:
                print(f"  [skip idx={idx}] Inference error: {e}")
                continue

        pred_masks_tensor = output_dict["pred_masks"][0]
        gt_masks_tensor = output_dict["gt_masks"][0]
        if gt_masks_tensor.shape[0] == 0 or int((gt_masks_tensor > 0).sum().item()) == 0:
            continue

        final_answer = answer
        llm_response_str = None
        if args.use_llm_response:
            llm_resp = generate_llm_response(
                model=model,
                tokenizer=tokenizer,
                batch_gpu=batch_gpu,
                max_new_tokens=args.max_new_tokens,
            )
            if llm_resp:
                llm_response_str = llm_resp
                final_answer = llm_resp

        p_cats = [c.strip() for c in re.findall(r"<p>\s*(.*?)\s*</p>", final_answer) if c.strip()]
        if not p_cats:
            p_cats = [extract_category(question, args.dataset_type, fallback_text=final_answer)]

        gt_masks = []
        for g_idx in range(gt_masks_tensor.shape[0]):
            c_name = p_cats[g_idx] if g_idx < len(p_cats) else p_cats[-1]
            g_bin = (gt_masks_tensor[g_idx].detach().cpu().numpy() > 0).astype(np.uint8)
            gt_masks.append((g_bin, c_name))

        pred_masks = []
        for p_idx in range(pred_masks_tensor.shape[0]):
            c_name = p_cats[p_idx] if p_idx < len(p_cats) else p_cats[-1]
            p_bin = (pred_masks_tensor[p_idx].detach().float().cpu().numpy() > 0).astype(np.uint8)
            pred_masks.append((p_bin, c_name))

        try:
            image_rgb = load_original_image(image_path)
        except Exception as e:
            print(f"  [skip idx={idx}] Image load error: {e}")
            continue

        gt_overlay = image_rgb.copy()
        for mask_bin, _ in gt_masks:
            gt_overlay = overlay_mask_on_image(
                gt_overlay,
                mask_bin,
                color_rgb=chosen_color_rgb,
                alpha=args.overlay_alpha,
                contour_width=args.contour_width,
                halo=args.halo,
            )

        pred_overlay = image_rgb.copy()
        for mask_bin, _ in pred_masks:
            pred_overlay = overlay_mask_on_image(
                pred_overlay,
                mask_bin,
                color_rgb=chosen_color_rgb,
                alpha=args.overlay_alpha,
                contour_width=args.contour_width,
                halo=args.halo,
            )

        stem = os.path.splitext(os.path.basename(image_path))[0]
        cat_tag = sanitize_filename(p_cats[0])
        file_base = f"{saved_count:04d}_{stem}_{cat_tag}"
        img_filename = f"{file_base}.png"

        img_out_path = os.path.join(img_dir, img_filename)
        Image.fromarray(image_rgb).save(img_out_path)

        gt_out_path = os.path.join(gt_dir, img_filename)
        Image.fromarray(gt_overlay).save(gt_out_path)

        pred_out_path = os.path.join(pred_dir, img_filename)
        Image.fromarray(pred_overlay).save(pred_out_path)

        if args.save_binary_mask:
            h, w = image_rgb.shape[:2]
            combined_gt = np.zeros((h, w), dtype=np.uint8)
            for m_bin, _ in gt_masks:
                m_res = cv2.resize(m_bin, (w, h), interpolation=cv2.INTER_NEAREST) if m_bin.shape != (h, w) else m_bin
                combined_gt = np.maximum(combined_gt, m_res * 255)
            Image.fromarray(combined_gt).save(os.path.join(bin_gt_dir, img_filename))

            combined_pred = np.zeros((h, w), dtype=np.uint8)
            for m_bin, _ in pred_masks:
                m_res = cv2.resize(m_bin, (w, h), interpolation=cv2.INTER_NEAREST) if m_bin.shape != (h, w) else m_bin
                combined_pred = np.maximum(combined_pred, m_res * 255)
            Image.fromarray(combined_pred).save(os.path.join(bin_pred_dir, img_filename))

        qa_data = {
            "sample_index": saved_count,
            "dataset_index": idx,
            "filename": img_filename,
            "original_image_path": image_path,
            "categories": p_cats,
            "question": question.strip(),
            "ground_truth_answer": answer.strip(),
            "llm_response": llm_response_str.strip() if llm_response_str else None,
            "final_answer": final_answer.strip(),
            "paths": {
                "image": os.path.relpath(img_out_path, args.output_dir),
                "ground_truth": os.path.relpath(gt_out_path, args.output_dir),
                "pred_mask": os.path.relpath(pred_out_path, args.output_dir),
            },
        }

        qa_json_path = os.path.join(qa_dir, f"{file_base}.json")
        with open(qa_json_path, "w", encoding="utf-8") as f:
            json.dump(qa_data, f, indent=2, ensure_ascii=False)

        all_qa_records.append(qa_data)
        saved_count += 1

        print(
            f"  [{saved_count}/{args.num_samples}] Saved: {img_filename} "
            f"(cat: {p_cats[0]})"
        )

    if saved_count == 0:
        print("\nERROR: No valid samples with masks could be processed. Exiting.")
        sys.exit(1)

    master_json_path = os.path.join(args.output_dir, "qa_results.json")
    with open(master_json_path, "w", encoding="utf-8") as f:
        json.dump(all_qa_records, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Export Complete!")
    print(f"Total samples saved:     {saved_count}")
    print(f"Output root folder:      {os.path.abspath(args.output_dir)}")
    print(f"  |-- ground_truth/      ({saved_count} images)")
    print(f"  |-- Image/             ({saved_count} images)")
    print(f"  |-- pred_mask/         ({saved_count} images)")
    print(f"  |-- qa/                ({saved_count} per-sample JSON files)")
    print(f"  \\-- qa_results.json    (consolidated QA record)")
    print("=" * 60)


if __name__ == "__main__":
    main(sys.argv[1:])