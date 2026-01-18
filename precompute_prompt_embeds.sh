python examples/qwen_image/model_training/precompute_image_latents.py \
  --dataset_base_path /vast/users/zhenyu.xie/tungdt/code/silverai/edited_results \
  --dataset_metadata_path /vast/users/zhenyu.xie/tungdt/code/silverai/edited_results/metadata_qwen_image_edit.json \
  --output_metadata_path /vast/users/zhenyu.xie/tungdt/code/silverai/edited_results/metadata_qwen_image_edit.with_latents.json \
  --output_latent_dir image_latents/qwen_image_edit_2511 \
  --max_pixels 1048576 \
  --vae_path models/Qwen/Qwen-Image-Edit-2511/vae/diffusion_pytorch_model.safetensors \
  --device cuda
