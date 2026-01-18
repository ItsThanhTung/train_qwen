import argparse
import json
import os
import glob
from typing import Any

import torch
from PIL import Image

from diffsynth.models.model_loader import ModelPool
from diffsynth.core.data.operators import (
    ToAbsolutePath,
    LoadImage,
    ImageCropAndResize,
    SequencialProcess,
    RouteByType,
)


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _sorted_glob(pattern: str):
    paths = glob.glob(pattern)
    paths.sort()
    return paths


def _calc_dimensions(target_area: int, ratio: float):
    # Match QwenImageUnit_EditImageEmbedder.calculate_dimensions()
    width = (target_area * ratio) ** 0.5
    height = width / ratio
    width = round(width / 32) * 32
    height = round(height / 32) * 32
    return int(width), int(height)


def _edit_image_auto_resize(img: Image.Image):
    # Match QwenImageUnit_EditImageEmbedder.edit_image_auto_resize()
    w, h = _calc_dimensions(1024 * 1024, img.size[0] / img.size[1])
    return img.resize((w, h))


def _extract_masked_hidden(hidden_states: torch.Tensor, mask: torch.Tensor):
    # Match QwenImageUnit_PromptEmbedder.extract_masked_hidden()
    bool_mask = mask.bool()
    valid_lengths = bool_mask.sum(dim=1)
    selected = hidden_states[bool_mask]
    split_result = torch.split(selected, valid_lengths.tolist(), dim=0)
    return split_result


@torch.no_grad()
def compute_prompt_emb_edit(text_encoder, processor, device: str, torch_dtype: torch.dtype, prompt: str, edit_image: Any):
    # Match QwenImageUnit_PromptEmbedder.encode_prompt_edit / process() output format.
    template = (
        "<|im_start|>system\n"
        "Describe the key features of the input image (color, shape, size, texture, objects, background), "
        "then explain how the user's text instruction should alter or modify the image. Generate a new image "
        "that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    drop_idx = 64
    txt = [template.format(prompt)]

    model_inputs = processor(text=txt, images=edit_image, padding=True, return_tensors="pt").to(device)
    hidden_states = text_encoder(
        input_ids=model_inputs.input_ids,
        attention_mask=model_inputs.attention_mask,
        pixel_values=model_inputs.pixel_values,
        image_grid_thw=model_inputs.image_grid_thw,
        output_hidden_states=True,
    )[-1]

    split_hidden_states = _extract_masked_hidden(hidden_states, model_inputs.attention_mask)
    split_hidden_states = [e[drop_idx:] for e in split_hidden_states]

    attn_mask_list = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split_hidden_states]
    max_seq_len = max([e.size(0) for e in split_hidden_states])
    prompt_emb = torch.stack([torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in split_hidden_states])
    prompt_emb_mask = torch.stack([torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attn_mask_list])

    prompt_emb = prompt_emb.to(dtype=torch_dtype, device=device)
    prompt_emb_mask = prompt_emb_mask.to(device=device)
    return prompt_emb, prompt_emb_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_base_path", type=str, required=True)
    parser.add_argument("--dataset_metadata_path", type=str, required=True)
    parser.add_argument("--output_metadata_path", type=str, required=True)
    parser.add_argument("--output_emb_dir", type=str, default="prompt_embeds/qwen_image_edit_2511")
    parser.add_argument("--max_pixels", type=int, default=1048576)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)

    parser.add_argument("--text_encoder_dir", type=str, required=True, help="Directory containing model-00001-of-*.safetensors shards.")
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--processor_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    with open(args.dataset_metadata_path, "r") as f:
        metadata = json.load(f)

    # Build the same main_data_operator used by training dataset
    image_operator = RouteByType(
        operator_map=[
            (str, ToAbsolutePath(args.dataset_base_path) >> LoadImage() >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)),
            (list, SequencialProcess(ToAbsolutePath(args.dataset_base_path) >> LoadImage() >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16))),
        ]
    )

    # Load tokenizer + processor
    from transformers import Qwen2Tokenizer, Qwen2VLProcessor
    tokenizer = Qwen2Tokenizer.from_pretrained(args.tokenizer_path)
    processor = Qwen2VLProcessor.from_pretrained(args.processor_path)

    # Load text encoder only
    shard_paths = _sorted_glob(os.path.join(args.text_encoder_dir, "model-*.safetensors"))
    if len(shard_paths) == 0:
        raise ValueError(f"No text encoder shard files found under: {args.text_encoder_dir}")

    model_pool = ModelPool()
    vram_config = model_pool.default_vram_config()
    vram_config["computation_device"] = args.device
    vram_config["computation_dtype"] = torch.bfloat16
    model_pool.auto_load_model(shard_paths, vram_config=vram_config)
    text_encoder = model_pool.fetch_model("qwen_image_text_encoder")
    if text_encoder is None:
        raise RuntimeError("Failed to load qwen_image_text_encoder. Check the shard paths and model config hashing.")

    out_emb_dir_abs = os.path.join(args.dataset_base_path, args.output_emb_dir)
    _ensure_dir(out_emb_dir_abs)

    # Load existing metadata if resuming
    new_metadata = []
    if os.path.exists(args.output_metadata_path):
        print(f"Found existing metadata file: {args.output_metadata_path}")
        print("Loading existing progress...")
        with open(args.output_metadata_path, "r") as f:
            existing_metadata = json.load(f)
        # Ensure metadata list matches input length
        if len(existing_metadata) >= len(metadata):
            new_metadata = existing_metadata[:len(metadata)]
        else:
            new_metadata = existing_metadata + [None] * (len(metadata) - len(existing_metadata))
        processed_count = sum(1 for m in new_metadata if m is not None and "prompt_emb" in m and "prompt_emb_mask" in m)
        print(f"Found {processed_count} already processed items. Resuming from remaining items...")
    else:
        new_metadata = [None] * len(metadata)

    for i in range(len(metadata)):
        item = metadata[i]
        
        # Check if embeddings already exist for this item
        emb_rel = os.path.join(args.output_emb_dir, f"{i:08d}_prompt_emb.pt")
        mask_rel = os.path.join(args.output_emb_dir, f"{i:08d}_prompt_emb_mask.pt")
        emb_path = os.path.join(args.dataset_base_path, emb_rel)
        mask_path = os.path.join(args.dataset_base_path, mask_rel)
        
        # Check if already processed (files exist and in metadata)
        already_processed = (
            os.path.exists(emb_path) and 
            os.path.exists(mask_path) and
            i < len(new_metadata) and
            new_metadata[i] is not None and
            new_metadata[i].get("prompt_emb") == emb_rel and
            new_metadata[i].get("prompt_emb_mask") == mask_rel
        )
        
        if already_processed:
            if (i + 1) % 100 == 0:
                print(f"Skipped already processed item {i+1}/{len(metadata)}")
            continue
        
        prompt = item.get("prompt", "")
        edit_image_path = item.get("edit_image", None)
        if edit_image_path is None:
            raise ValueError(f"Missing edit_image for item {i}")

        # Match training: dataset operator first, then EditImageEmbedder auto-resize (edit_image_auto_resize=True).
        edit_image = image_operator(edit_image_path)
        if isinstance(edit_image, list):
            edit_image = [_edit_image_auto_resize(img) for img in edit_image]
        else:
            edit_image = _edit_image_auto_resize(edit_image)

        prompt_emb, prompt_emb_mask = compute_prompt_emb_edit(
            text_encoder=text_encoder,
            processor=processor,
            device=args.device,
            torch_dtype=torch.bfloat16,
            prompt=prompt,
            edit_image=edit_image,
        )

        # Save as .pt (torch.save) - reuse paths from check above
        torch.save(prompt_emb.cpu(), emb_path)
        torch.save(prompt_emb_mask.cpu(), mask_path)

        # Update or create metadata entry
        item_out = dict(item)
        item_out["prompt_emb"] = emb_rel
        item_out["prompt_emb_mask"] = mask_rel
        new_metadata[i] = item_out

        # Save metadata incrementally after each item
        with open(args.output_metadata_path, "w") as f:
            json.dump(new_metadata, f, indent=2)

        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(metadata)} (saved to {args.output_metadata_path})")
    
    print(f"Completed! Final metadata saved to: {args.output_metadata_path}")


if __name__ == "__main__":
    main()

