import json
import os
import pickle
import random

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from .rs_dataset_utils import RSBaseDataset
from .utils import EXPAND_QUESTION_LIST, SHORT_QUESTION_LIST


def _resolve_rrsisd_root(base_image_dir: str, ds_name: str) -> str:
    candidates = [
        os.path.join(base_image_dir, ds_name),
        os.path.join(base_image_dir, "refer_seg"),
        base_image_dir,
    ]
    for root in candidates:
        if os.path.isdir(os.path.join(root, "rrsisd")):
            return root
    raise FileNotFoundError(
        f"Could not find 'rrsisd' directory under any of: {candidates}"
    )


def _parse_rrsisd_spec(dataset_spec: str):
    parts = dataset_spec.split("|")
    ds_name = parts[0]
    if len(parts) == 2:
        return ds_name, "unc", parts[1]
    if len(parts) == 3:
        return ds_name, parts[1], parts[2]
    raise ValueError(f"Invalid RRSISD dataset spec: {dataset_spec!r}")


class _RRSISDIndex:
    def __init__(self, data_root: str, split_by: str = "unc"):
        data_dir = os.path.join(data_root, "rrsisd")
        ref_file = os.path.join(data_dir, f"refs({split_by}).p")
        instances_file = os.path.join(data_dir, "instances.json")

        with open(ref_file, "rb") as f:
            self.refs = pickle.load(f)
        with open(instances_file, "rb") as f:
            instances = json.load(f)

        self.Anns = {ann["id"]: ann for ann in instances["annotations"]}
        self.Imgs = {img["id"]: img for img in instances["images"]}
        self.Refs = {ref["ref_id"]: ref for ref in self.refs}

    def get_ref_ids(self, split: str):
        if split == "test":
            return [r["ref_id"] for r in self.refs if "test" in r["split"]]
        if split in ("train", "val"):
            return [r["ref_id"] for r in self.refs if r["split"] == split]
        raise ValueError(f"Unknown RRSISD split: {split!r}")

    def get_mask(self, ref_entry):
        ann = self.Anns[ref_entry["ann_id"]]
        image = self.Imgs[ref_entry["image_id"]]
        seg = ann["segmentation"]
        if not seg:
            return np.zeros((image["height"], image["width"]), dtype=np.uint8)
        if isinstance(seg, list) and isinstance(seg[0], list):
            rle = mask_utils.frPyObjects(seg, image["height"], image["width"])
        else:
            rle = seg
            if isinstance(rle, dict):
                if not isinstance(rle["counts"], bytes):
                    rle = {**rle, "counts": rle["counts"].encode()}
            else:
                rle = [
                    {**r, "counts": r["counts"].encode()}
                    if not isinstance(r["counts"], bytes)
                    else r
                    for r in rle
                ]
        m = mask_utils.decode(rle)
        if m.ndim == 3:
            m = np.sum(m, axis=2)
        return m.astype(np.uint8)


def _build_rrsisd_index(base_image_dir: str, dataset_spec: str, allow_multi: bool):
    ds_name, split_by, split = _parse_rrsisd_spec(dataset_spec)
    data_root = _resolve_rrsisd_root(base_image_dir, ds_name)
    refer = _RRSISDIndex(data_root, split_by)

    splits = split.split("_") if allow_multi else [split]
    entries = []
    for sp in splits:
        sp_lower = sp.lower()
        split_name = "val" if "val" in sp_lower else ("test" if "test" in sp_lower else "train")
        for ref_id in refer.get_ref_ids(split=split_name):
            ref_entry = refer.Refs[ref_id]
            img_info = refer.Imgs[ref_entry["image_id"]]
            image_path = os.path.join(
                data_root, "images/rrsisd/JPEGImages", img_info["file_name"]
            )
            sentences = [
                (s.get("raw") or s.get("sent", "")).strip()
                for s in ref_entry["sentences"]
                if (s.get("raw") or s.get("sent", "")).strip()
            ]
            if not sentences:
                continue
            entries.append((ref_entry, image_path, sentences))
    return refer, entries


def _read_rrsisd_sample(refer: _RRSISDIndex, ref_entry, image_path: str, mask_dtype):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read RRSISD image: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    raw_mask = refer.get_mask(ref_entry)
    binary_mask = (raw_mask > 0).astype(mask_dtype)
    return image_rgb, binary_mask


class RRSISDDataset(RSBaseDataset):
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
        rrsisd_data="RRSISD|train",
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

        self.refer, self.entries = _build_rrsisd_index(
            base_image_dir, rrsisd_data, allow_multi=True
        )
        print("number of RRSISD samples: ", len(self.entries))

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        idx = random.randint(0, len(self.entries) - 1)
        ref_entry, image_path, sentences = self.entries[idx]
        phrase = random.choice(sentences)

        image_rgb, binary_mask = _read_rrsisd_sample(
            self.refer, ref_entry, image_path, np.float32
        )
        ori_size = image_rgb.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image_rgb)
        masks = torch.from_numpy(np.expand_dims(binary_mask, axis=0))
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


class RRSISDValDataset(RSBaseDataset):
    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        val_dataset="RRSISD|test",
        image_size=1024,
        seg_token_num=1,
        pad_val_clip_images=False,
        masks_process_with_clip=False,
        preprocessor_config="",
    ):
        self.base_image_dir = base_image_dir
        self.tokenizer = tokenizer
        self.data_type = "rrsisd"

        self._init_vision_processors(
            vision_tower=vision_tower,
            image_size=image_size,
            seg_token_num=seg_token_num,
            pad_clip_images=pad_val_clip_images,
            masks_process_with_clip=masks_process_with_clip,
            preprocessor_config=preprocessor_config,
        )

        self.refer, self.entries = _build_rrsisd_index(
            base_image_dir, val_dataset, allow_multi=False
        )
        print(f"number of RRSISD ({val_dataset}) samples: ", len(self.entries))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        ref_entry, image_path, sentences = self.entries[idx]
        phrase = sentences[0]

        image_rgb, binary_mask = _read_rrsisd_sample(
            self.refer, ref_entry, image_path, np.uint8
        )
        ori_size = image_rgb.shape[:2]

        image_sam, image_clip, resize, clip_resize = self.prepare_images(image_rgb)
        masks = torch.from_numpy(np.expand_dims(binary_mask, axis=0))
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
