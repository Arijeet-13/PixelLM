import glob
import json
import os
import random

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from .rs_dataset_utils import (
    RSBaseDataset,
    build_conversations,
    format_seg_token,
    resolve_dataset_root,
)
from .utils import (
    DEFAULT_IMAGE_TOKEN,
    EXPAND_LONG_QUESTION_LIST,
    LONG_QUESTION_LIST,
)


def _load_lasers_samples(base_image_dir: str, dataset_spec: str, require_masks: bool):
    parts = dataset_spec.split("|")
    ds_name = parts[0]
    split_arg = parts[1] if len(parts) > 1 else "train"
    explicit_json = parts[2] if len(parts) > 2 else None

    root = resolve_dataset_root(base_image_dir, ds_name, extra_subdirs=("rs_reason_seg",))

    if split_arg.endswith(".json"):
        sub_split = (
            "train"
            if "train" in split_arg.lower()
            else ("val" if "val" in split_arg.lower() else "test")
        )
        split_specs = [(sub_split, split_arg)]
    else:
        split_specs = [(sp, explicit_json) for sp in split_arg.split("_")]

    samples = []
    skipped = 0
    for sp, json_name in split_specs:
        images_dir = os.path.join(root, sp, "images")
        ann_dir = os.path.join(root, sp, "annotations")
        if json_name is not None:
            json_paths = [os.path.join(ann_dir, json_name)]
        else:
            json_paths = sorted(glob.glob(os.path.join(ann_dir, "*.json")))

        if not json_paths:
            raise FileNotFoundError(f"No LaSeRS annotation JSON files found in {ann_dir}")

        for json_path in json_paths:
            if not os.path.isfile(json_path):
                raise FileNotFoundError(f"LaSeRS annotation file not found: {json_path}")
            with open(json_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
            for info in entries:
                if require_masks:
                    rle_list = info.get("mask")
                    seg_count = info.get("answer", "").count("[SEG]")
                    if not rle_list or seg_count == 0 or len(rle_list) != seg_count:
                        skipped += 1
                        continue
                image_path = os.path.join(images_dir, info["image_name"])
                samples.append((image_path, info))

    if skipped:
        print(f"[LaSeRS] Skipped {skipped} samples without matching [SEG] masks.")
    return samples


def _decode_rle_masks(rle_list, dtype=np.float32) -> np.ndarray:
    masks = []
    for rle in rle_list:
        if isinstance(rle, dict) and isinstance(rle.get("counts"), str):
            rle = {**rle, "counts": rle["counts"].encode("utf-8")}
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = np.sum(decoded, axis=2)
        masks.append((decoded > 0).astype(dtype))
    return np.stack(masks, axis=0)


class LaSeRSDataset(RSBaseDataset):
    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        samples_per_epoch=500 * 8 * 2 * 10,
        precision: str = "fp32",
        image_size: int = 224,
        num_classes_per_sample: int = 3,
        exclude_val=False,
        lasers_data="LaSeRS|train",
        num_classes_per_question=1,
        seg_token_num=1,
        pad_train_clip_images=False,
        masks_process_with_clip=False,
        preprocessor_config="",
        use_expand_question_list=False,
    ):
        self.exclude_val = exclude_val
        self.samples_per_epoch = samples_per_epoch
        self.num_classes_per_sample = num_classes_per_sample
        self.num_classes_per_question = num_classes_per_question
        self.base_image_dir = base_image_dir
        self.tokenizer = tokenizer
        self.precision = precision

        self._init_vision_processors(
            vision_tower=vision_tower,
            image_size=image_size,
            seg_token_num=seg_token_num,
            pad_clip_images=pad_train_clip_images,
            masks_process_with_clip=masks_process_with_clip,
            preprocessor_config=preprocessor_config,
        )

        self.long_question_list = list(LONG_QUESTION_LIST)
        if use_expand_question_list:
            self.long_question_list.extend(EXPAND_LONG_QUESTION_LIST)

        self.samples = _load_lasers_samples(
            base_image_dir, lasers_data, require_masks=True
        )
        if len(self.samples) == 0:
            raise RuntimeError(f"No valid training samples found for {lasers_data}")
        print("number of LaSeRS samples: ", len(self.samples))

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        idx = random.randint(0, len(self.samples) - 1)
        image_path, data_info = self.samples[idx]

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ori_size = image.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image)

        masks_np = _decode_rle_masks(data_info["mask"], dtype=np.float32)
        masks = torch.from_numpy(masks_np)
        masks, label = self.finalize_masks(masks, image_clip, ori_size)

        ref = data_info["description"].strip()
        raw_answer = data_info["answer"].strip()
        seg_token = format_seg_token(self.seg_token_num)
        answer = (
            raw_answer
            if self.seg_token_num == 1
            else raw_answer.replace("[SEG]", seg_token)
        )

        question = random.choice(self.long_question_list).format(sent=ref)
        questions = [question]
        conversations = build_conversations(questions, [answer])
        sampled_sents = [ref]

        return (
            image_path,
            image_sam,
            image_clip,
            conversations,
            masks,
            label,
            resize,
            clip_resize,
            questions,
            sampled_sents,
        )


class LaSeRSValDataset(RSBaseDataset):
    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        val_dataset="LaSeRS|test",
        image_size=1024,
        seg_token_num=1,
        pad_val_clip_images=False,
        masks_process_with_clip=False,
        preprocessor_config="",
    ):
        self.base_image_dir = base_image_dir
        self.tokenizer = tokenizer
        self.data_type = "lasers"

        self._init_vision_processors(
            vision_tower=vision_tower,
            image_size=image_size,
            seg_token_num=seg_token_num,
            pad_clip_images=pad_val_clip_images,
            masks_process_with_clip=masks_process_with_clip,
            preprocessor_config=preprocessor_config,
        )

        self.samples = _load_lasers_samples(
            base_image_dir, val_dataset, require_masks=False
        )
        print(f"number of LaSeRS ({val_dataset}) samples: ", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, data_info = self.samples[idx]

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ori_size = image.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image)

        raw_answer = data_info.get("answer", "").strip()
        rle_list = data_info.get("mask")
        if rle_list:
            masks_np = _decode_rle_masks(rle_list, dtype=np.uint8)
        else:
            fallback_num = max(raw_answer.count("[SEG]"), 1)
            masks_np = np.zeros((fallback_num, ori_size[0], ori_size[1]), dtype=np.uint8)

        masks = torch.from_numpy(masks_np)
        masks, labels = self.finalize_masks(masks, image_clip, ori_size)

        ref = data_info["description"].strip()
        _seg = format_seg_token(self.seg_token_num)
        num_masks = masks_np.shape[0]
        if raw_answer and raw_answer.count("[SEG]") == num_masks:
            answer = raw_answer if self.seg_token_num == 1 else raw_answer.replace("[SEG]", _seg)
        else:
            answer = ", ".join([_seg] * num_masks) + "."

        question = DEFAULT_IMAGE_TOKEN + f"\n {ref} Please output segmentation mask."
        conversations = build_conversations([question], [answer])
        inference = True

        return (
            image_path,
            image_sam,
            image_clip,
            conversations,
            masks,
            labels,
            resize,
            clip_resize,
            None,
            None,
            False,
            inference,
        )
