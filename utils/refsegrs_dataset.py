import os
import random
import re

import cv2
import numpy as np
import torch

from .rs_dataset_utils import RSBaseDataset, resolve_dataset_root
from .utils import EXPAND_QUESTION_LIST, SHORT_QUESTION_LIST


def _load_refsegrs_samples(base_image_dir: str, dataset_spec: str, allow_multi: bool):
    ds_name, split = dataset_spec.split("|")
    root = resolve_dataset_root(base_image_dir, ds_name, extra_subdirs=("refer_seg",))
    images_root = os.path.join(root, "images")
    masks_root = os.path.join(root, "masks")

    splits = split.split("_") if allow_multi else [split]
    samples = []
    for sp in splits:
        sp_lower = sp.lower()
        if "val" in sp_lower:
            txt_name = "output_phrase_val.txt"
        elif "test" in sp_lower:
            txt_name = "output_phrase_test.txt"
        else:
            txt_name = "output_phrase_train.txt"

        txt_path = os.path.join(root, txt_name)
        if not os.path.isfile(txt_path):
            raise FileNotFoundError(f"RefSegRS phrase file not found: {txt_path}")

        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                match = re.match(r"(\d+)\s+(.*)", line.strip())
                if not match:
                    continue
                sample_id, ref = match.group(1), match.group(2).strip()
                image_path = os.path.join(images_root, f"{sample_id}.tif")
                mask_path = os.path.join(masks_root, f"{sample_id}.tif")
                samples.append((image_path, mask_path, ref))

    return samples


def _read_refsegrs_pair(image_path: str, mask_path: str, mask_dtype):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read RefSegRS image: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw_mask is None:
        raise FileNotFoundError(f"Could not read RefSegRS mask: {mask_path}")
    binary_mask = (raw_mask > 0).astype(mask_dtype)
    return image_rgb, binary_mask


class RefSegRSDataset(RSBaseDataset):
    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        samples_per_epoch=500 * 8 * 2 * 10,
        precision: str = "fp32",
        image_size: int = 224,
        num_classes_per_sample: int = 1,
        exclude_val=False,
        refsegrs_data="RefSegRS|train",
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

        self.short_question_list = list(SHORT_QUESTION_LIST)
        if use_expand_question_list:
            self.short_question_list.extend(EXPAND_QUESTION_LIST)

        self.samples = _load_refsegrs_samples(
            base_image_dir, refsegrs_data, allow_multi=True
        )
        print("number of RefSegRS samples: ", len(self.samples))

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        idx = random.randint(0, len(self.samples) - 1)
        image_path, mask_path, ref = self.samples[idx]
        image_rgb, binary_mask = _read_refsegrs_pair(image_path, mask_path, np.float32)
        ori_size = image_rgb.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image_rgb)
        masks = torch.from_numpy(np.expand_dims(binary_mask, axis=0))
        masks, label = self.finalize_masks(masks, image_clip, ori_size)

        conversations, questions, sampled_classes = self.build_refer_train_conversations(
            ref, self.short_question_list
        )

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
            sampled_classes,
        )


class RefSegRSValDataset(RSBaseDataset):
    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        val_dataset="RefSegRS|test",
        image_size=1024,
        seg_token_num=1,
        pad_val_clip_images=False,
        masks_process_with_clip=False,
        preprocessor_config="",
    ):
        self.base_image_dir = base_image_dir
        self.tokenizer = tokenizer
        self.data_type = "refsegrs"

        self._init_vision_processors(
            vision_tower=vision_tower,
            image_size=image_size,
            seg_token_num=seg_token_num,
            pad_clip_images=pad_val_clip_images,
            masks_process_with_clip=masks_process_with_clip,
            preprocessor_config=preprocessor_config,
        )

        self.samples = _load_refsegrs_samples(
            base_image_dir, val_dataset, allow_multi=False
        )
        print(f"number of RefSegRS ({val_dataset}) samples: ", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, mask_path, ref = self.samples[idx]
        image_rgb, binary_mask = _read_refsegrs_pair(image_path, mask_path, np.uint8)
        ori_size = image_rgb.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image_rgb)
        masks = torch.from_numpy(np.expand_dims(binary_mask, axis=0))
        masks, labels = self.finalize_masks(masks, image_clip, ori_size)

        conversations = self.build_refer_val_conversations(ref)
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
