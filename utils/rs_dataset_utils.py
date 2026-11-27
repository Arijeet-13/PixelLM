import os
import random
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.segment_anything.utils.transforms import ResizeLongestSide

from .utils import (
    ANSWER_LIST,
    DEFAULT_IMAGE_TOKEN,
    EXPAND_QUESTION_LIST,
    SHORT_QUESTION_LIST,
)


def transform_mask(masks: torch.Tensor, size: int) -> torch.Tensor:
    height, width = masks.shape[-2:]
    short, long = (width, height) if width <= height else (height, width)
    new_short, new_long = size, int(size * long / short)
    new_shape = (new_long, new_short) if width <= height else (new_short, new_long)
    masks = F.interpolate(masks[None].float(), size=new_shape, mode="nearest")[0].bool()

    orig_height, orig_width = new_shape
    crop_height, crop_width = int(size), int(size)
    top = (orig_height - crop_height) // 2
    bottom = top + crop_height
    left = (orig_width - crop_width) // 2
    right = left + crop_width
    assert top >= 0 and bottom <= orig_height and left >= 0 and right <= orig_width
    return masks[..., top:bottom, left:right]


def resolve_dataset_root(base_image_dir: str, ds_name: str, extra_subdirs=()) -> str:
    candidates = [os.path.join(base_image_dir, ds_name)]
    for sub in extra_subdirs:
        candidates.append(os.path.join(base_image_dir, sub, ds_name))
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def format_seg_token(seg_token_num: int) -> str:
    if seg_token_num == 1:
        return "[SEG]"
    return " ".join(f"[SEG{i}]" for i in range(seg_token_num))


def build_conversations(questions, answers):
    conversations = []
    conv = conversation_lib.default_conversation.copy()
    for question, answer in zip(questions, answers):
        conv.messages = []
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        conversations.append(conv.get_prompt())
    return conversations


class RSBaseDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def _init_vision_processors(
        self,
        vision_tower: str,
        image_size: int = 1024,
        seg_token_num: int = 1,
        pad_clip_images: bool = False,
        masks_process_with_clip: bool = False,
        preprocessor_config: str = "",
    ):
        self.image_size = image_size
        self.seg_token_num = seg_token_num
        self.pad_clip_images = pad_clip_images
        self.masks_process_with_clip = masks_process_with_clip
        self.transform = ResizeLongestSide(image_size)
        self.clip_image_processor = (
            CLIPImageProcessor.from_pretrained(vision_tower)
            if preprocessor_config == ""
            else CLIPImageProcessor.from_pretrained(preprocessor_config)
        )
        self.transform_clip = ResizeLongestSide(
            self.clip_image_processor.size["shortest_edge"]
        )

    def preprocess(self, x: torch.Tensor, decoder_image_size: int) -> torch.Tensor:
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = decoder_image_size - h
        padw = decoder_image_size - w
        return F.pad(x, (0, padw, 0, padh))

    def prepare_images(self, image_rgb):
        if self.pad_clip_images:
            image_clip = self.transform_clip.apply_image(image_rgb)
            clip_resize = image_clip.shape[:2]
            image_clip = self.preprocess(
                torch.from_numpy(image_clip).permute(2, 0, 1).contiguous(),
                self.clip_image_processor.size["shortest_edge"],
            )
        else:
            image_clip = self.clip_image_processor.preprocess(
                image_rgb, return_tensors="pt"
            )["pixel_values"][0]
            clip_resize = image_clip.shape[-2:]

        image_sam = self.transform.apply_image(image_rgb)
        resize = image_sam.shape[:2]
        image_sam = self.preprocess(
            torch.from_numpy(image_sam).permute(2, 0, 1).contiguous(),
            self.img_size,
        )
        return image_sam, image_clip, resize, clip_resize

    def finalize_masks(self, masks: torch.Tensor, image_clip: torch.Tensor, ori_size):
        if len(masks) > 0:
            label = torch.ones(masks.shape[1], masks.shape[2]) * self.ignore_label
        else:
            label = torch.ones(ori_size) * self.ignore_label

        if self.masks_process_with_clip:
            mask_shape = image_clip.shape[-1]
            if len(masks) == 0:
                masks = torch.zeros(0, mask_shape, mask_shape)
            else:
                masks = transform_mask(masks, mask_shape)
        return masks, label

    def build_refer_train_conversations(self, phrase: str, question_list=None):
        q_list = question_list if question_list is not None else SHORT_QUESTION_LIST
        phrase_clean = phrase.strip()
        question = random.choice(q_list).format(class_name=phrase_clean.lower())
        seg_token = format_seg_token(self.seg_token_num)
        answer = random.choice(ANSWER_LIST)
        if self.seg_token_num != 1:
            answer = answer.replace("[SEG]", seg_token)
        conversations = build_conversations([question], [answer])
        return conversations, [question], [phrase_clean]

    def build_refer_val_conversations(self, phrase: str):
        phrase_clean = phrase.strip()
        seg_token = format_seg_token(self.seg_token_num)
        question = (
            DEFAULT_IMAGE_TOKEN
            + f"\n What is {phrase_clean} in this image? Please output segmentation mask."
        )
        answer = f"{seg_token}."
        return build_conversations([question], [answer])

