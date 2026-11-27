import glob
import os
import random

import numpy as np
import torch

from .rs_dataset_utils import RSBaseDataset, resolve_dataset_root
from .utils import EXPAND_QUESTION_LIST, SHORT_QUESTION_LIST

_SPLIT_DIR_MAP = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}


def _load_risbench_split(base_image_dir: str, dataset_spec: str, allow_multi: bool):
    from datasets import Dataset as HFDataset, concatenate_datasets

    ds_name, split = dataset_spec.split("|")
    root = resolve_dataset_root(base_image_dir, ds_name, extra_subdirs=("refer_seg",))
    splits = split.split("_") if allow_multi else [split]

    shards = []
    for sp in splits:
        split_dir = _SPLIT_DIR_MAP.get(sp.lower(), sp)
        split_path = os.path.join(root, split_dir)
        if not os.path.isdir(split_path):
            raise FileNotFoundError(
                f"RISBench split directory does not exist: {split_path}"
            )
        arrow_files = sorted(glob.glob(os.path.join(split_path, "data-*.arrow")))
        if not arrow_files:
            arrow_files = sorted(glob.glob(os.path.join(split_path, "*.arrow")))
        if not arrow_files:
            raise FileNotFoundError(f"No Arrow files found in {split_path}")
        print(f"[RISBench] Found {len(arrow_files)} Arrow shards in {split_path}.")
        shards.extend(HFDataset.from_file(f) for f in arrow_files)

    hf_ds = concatenate_datasets(shards) if len(shards) > 1 else shards[0]
    required_columns = {"image", "mask", "phrase"}
    missing_columns = required_columns - set(hf_ds.column_names)
    if missing_columns:
        raise ValueError(
            f"RISBench is missing columns: {missing_columns}. Found: {hf_ds.column_names}"
        )
    return hf_ds, root, split


def _cache_pil_image(image_pil, cache_dir: str, idx: int) -> str:
    img_cache_path = os.path.join(cache_dir, f"{idx}.jpg")
    if not os.path.exists(img_cache_path):
        tmp_path = os.path.join(cache_dir, f".tmp_{os.getpid()}_{idx}.jpg")
        image_pil.save(tmp_path)
        os.replace(tmp_path, img_cache_path)
    return img_cache_path


def _extract_risbench_sample(sample, cache_dir: str, idx: int, mask_dtype):
    image_pil = sample["image"]
    mask_pil = sample["mask"]
    phrase = sample["phrase"].strip()

    if image_pil.mode != "RGB":
        image_pil = image_pil.convert("RGB")
    if mask_pil.mode != "L":
        mask_pil = mask_pil.convert("L")

    image_path = _cache_pil_image(image_pil, cache_dir, idx)
    image_rgb = np.array(image_pil)
    mask_np = (np.array(mask_pil) > 0).astype(mask_dtype)
    return image_path, image_rgb, mask_np, phrase


class RISBenchDataset(RSBaseDataset):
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
        risbench_data="RISBench|train",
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

        self.risbench, root, split_tag = _load_risbench_split(
            base_image_dir, risbench_data, allow_multi=True
        )
        self._img_cache_dir = os.path.join(root, ".risbench_cache", split_tag)
        os.makedirs(self._img_cache_dir, exist_ok=True)
        print("number of RISBench samples: ", len(self.risbench))

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        idx = random.randint(0, len(self.risbench) - 1)
        image_path, image_rgb, mask_np, phrase = _extract_risbench_sample(
            self.risbench[idx], self._img_cache_dir, idx, np.float32
        )
        ori_size = image_rgb.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image_rgb)
        masks = torch.from_numpy(np.expand_dims(mask_np, axis=0))
        masks, label = self.finalize_masks(masks, image_clip, ori_size)

        conversations, questions, sampled_classes = self.build_refer_train_conversations(
            phrase, self.short_question_list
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


class RISBenchValDataset(RSBaseDataset):
    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        val_dataset="RISBench|val",
        image_size=1024,
        seg_token_num=1,
        pad_val_clip_images=False,
        masks_process_with_clip=False,
        preprocessor_config="",
    ):
        self.base_image_dir = base_image_dir
        self.tokenizer = tokenizer
        self.data_type = "risbench"

        self._init_vision_processors(
            vision_tower=vision_tower,
            image_size=image_size,
            seg_token_num=seg_token_num,
            pad_clip_images=pad_val_clip_images,
            masks_process_with_clip=masks_process_with_clip,
            preprocessor_config=preprocessor_config,
        )

        self.risbench, root, split_tag = _load_risbench_split(
            base_image_dir, val_dataset, allow_multi=False
        )
        split_dir = _SPLIT_DIR_MAP.get(split_tag.lower(), split_tag)
        self._img_cache_dir = os.path.join(root, ".risbench_cache", split_dir)
        os.makedirs(self._img_cache_dir, exist_ok=True)
        print(f"number of RISBench {split_dir} samples: ", len(self.risbench))

    def __len__(self):
        return len(self.risbench)

    def __getitem__(self, idx):
        image_path, image_rgb, mask_np, phrase = _extract_risbench_sample(
            self.risbench[idx], self._img_cache_dir, idx, np.uint8
        )
        ori_size = image_rgb.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image_rgb)
        masks = torch.from_numpy(np.expand_dims(mask_np, axis=0))
        masks, labels = self.finalize_masks(masks, image_clip, ori_size)

        conversations = self.build_refer_val_conversations(phrase)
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
