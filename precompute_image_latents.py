import argparse
import json
import os
import glob
from typing import Any

import torch
from PIL import Image
import numpy as np
from einops import repeat

from diffsynth.models.model_loader import ModelPool
from diffsynth.core.data.operators import (
    ToAbsolutePath,
    LoadImage,
    ImageCropAndResize,
    SequencialProcess,
    RouteByType,
)
from diffsynth.pipelines.qwen_image import (
    QwenImageUnit_InputImageEmbedder,
    QwenImageUnit_EditImageEmbedder,
)


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _sorted_glob(pattern: str):
    paths = glob.glob(pattern)
    paths.sort()
    return paths


class MinimalScheduler:
    """Minimal scheduler mock for InputImageEmbedder"""
    def __init__(self):
        self.training = True


class MinimalPipeline:
    """Minimal pipeline mock to use with QwenImageUnit classes"""
    def __init__(self, vae, device="cuda", torch_dtype=torch.bfloat16):
        self.vae = vae
        self.device = device
        self.torch_dtype = torch_dtype
        self.scheduler = MinimalScheduler()
    
    def preprocess_image(self, image, torch_dtype=None, device=None, pattern="B C H W", min_value=-1, max_value=1):
        # Match BasePipeline.preprocess_image()
        image = torch.Tensor(np.array(image, dtype=np.float32))
        image = image.to(dtype=torch_dtype or self.torch_dtype, device=device or self.device)
        image = image * ((max_value - min_value) / 255) + min_value
        image = repeat(image, f"H W C -> {pattern}", **({"B": 1} if "B" in pattern else {}))
        return image
    
    def load_models_to_device(self, model_names):
        # No-op for minimal pipeline
        pass
    
    def generate_noise(self, shape, seed=None, rand_device="cpu", rand_torch_dtype=torch.float32, device=None, torch_dtype=None):
        # For InputImageEmbedder when training=True
        return torch.randn(shape, device=device or self.device, dtype=torch_dtype or self.torch_dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_base_path", type=str, required=True)
    parser.add_argument("--dataset_metadata_path", type=str, required=True)
    parser.add_argument("--output_metadata_path", type=str, required=True)
    parser.add_argument("--output_latent_dir", type=str, default="image_latents/qwen_image_edit_2511")
    parser.add_argument("--max_pixels", type=int, default=1048576)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--vae_path", type=str, required=True, help="Path to VAE model safetensors file")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tiled", action="store_true", help="Use tiled VAE encoding")
    parser.add_argument("--tile_size", type=int, default=128)
    parser.add_argument("--tile_stride", type=int, default=64)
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

    # Load VAE
    print(f"Loading VAE from: {args.vae_path}")
    model_pool = ModelPool()
    vram_config = model_pool.default_vram_config()
    vram_config["computation_device"] = args.device
    vram_config["computation_dtype"] = torch.bfloat16
    model_pool.auto_load_model(args.vae_path, vram_config=vram_config)
    vae = model_pool.fetch_model("qwen_image_vae")
    if vae is None:
        raise RuntimeError("Failed to load qwen_image_vae. Check the VAE path and model config hashing.")
    vae = vae.to(device=args.device)
    vae.eval()
    print("VAE loaded successfully")
    
    # Create minimal pipeline mock
    pipe = MinimalPipeline(vae=vae, device=args.device, torch_dtype=torch.bfloat16)
    
    # Create unit instances
    input_image_embedder = QwenImageUnit_InputImageEmbedder()
    edit_image_embedder = QwenImageUnit_EditImageEmbedder()

    out_latent_dir_abs = os.path.join(args.dataset_base_path, args.output_latent_dir)
    _ensure_dir(out_latent_dir_abs)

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
        processed_count = sum(
            1 for m in new_metadata 
            if m is not None 
            and "input_latents" in m 
            and "edit_latents" in m
        )
        print(f"Found {processed_count} already processed items. Resuming from remaining items...")
    else:
        new_metadata = [None] * len(metadata)

    for i in range(len(metadata)):
        item = metadata[i]
        
        # Check if latents already exist for this item
        input_latent_rel = os.path.join(args.output_latent_dir, f"{i:08d}_input_latents.pt")
        edit_latent_rel = os.path.join(args.output_latent_dir, f"{i:08d}_edit_latents.pt")
        input_latent_path = os.path.join(args.dataset_base_path, input_latent_rel)
        edit_latent_path = os.path.join(args.dataset_base_path, edit_latent_rel)
        
        # Check if already processed (files exist and in metadata)
        already_processed = (
            os.path.exists(input_latent_path) and 
            os.path.exists(edit_latent_path) and
            i < len(new_metadata) and
            new_metadata[i] is not None and
            new_metadata[i].get("input_latents") == input_latent_rel and
            new_metadata[i].get("edit_latents") == edit_latent_rel
        )
        
        if already_processed:
            if (i + 1) % 100 == 0:
                print(f"Skipped already processed item {i+1}/{len(metadata)}")
            continue

        original_image_path = item.get("image", None)
        edit_image_path = item.get("edit_image", None)
        
        if original_image_path is None:
            raise ValueError(f"Missing image for item {i}")
        if edit_image_path is None:
            raise ValueError(f"Missing edit_image for item {i}")

        # Process original image (for input_latents)
        # Use QwenImageUnit_InputImageEmbedder: dataset operator -> unit processes -> encode
        original_image = image_operator(original_image_path)
        if isinstance(original_image, list):
            original_image = original_image[0]  # Take first if list
        
        # Use InputImageEmbedder unit (with training=True, it returns input_latents)
        # Create dummy noise (not used when training=True, but required by unit)
        dummy_noise = pipe.generate_noise((1, 16, 256, 256))  # Dummy shape
        result = input_image_embedder.process(
            pipe=pipe,
            input_image=original_image,
            noise=dummy_noise,
            tiled=args.tiled,
            tile_size=args.tile_size,
            tile_stride=args.tile_stride,
        )
        input_latents = result["input_latents"]

        # Process edit image (for edit_latents)
        # Use QwenImageUnit_EditImageEmbedder: dataset operator -> unit processes (auto_resize + encode)
        edit_image = image_operator(edit_image_path)
        if isinstance(edit_image, list):
            edit_image = edit_image[0]  # Take first if list
        
        # Use EditImageEmbedder unit (handles auto_resize internally)
        result = edit_image_embedder.process(
            pipe=pipe,
            edit_image=edit_image,
            tiled=args.tiled,
            tile_size=args.tile_size,
            tile_stride=args.tile_stride,
            edit_image_auto_resize=True,
        )
        edit_latents = result["edit_latents"]

        # Save as .pt (torch.save) - reuse paths from check above
        torch.save(input_latents.cpu(), input_latent_path)
        torch.save(edit_latents.cpu(), edit_latent_path)

        # Update or create metadata entry
        if new_metadata[i] is None:
            item_out = dict(item)
        else:
            item_out = dict(new_metadata[i])
        item_out["input_latents"] = input_latent_rel
        item_out["edit_latents"] = edit_latent_rel
        new_metadata[i] = item_out

        # Save metadata incrementally after each item
        with open(args.output_metadata_path, "w") as f:
            json.dump(new_metadata, f, indent=2)

        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(metadata)} (saved to {args.output_metadata_path})")
    
    print(f"Completed! Final metadata saved to: {args.output_metadata_path}")


if __name__ == "__main__":
    main()
