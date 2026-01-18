accelerate launch examples/qwen_image/model_training/train.py \
  --dataset_base_path /vast/users/zhenyu.xie/tungdt/code/silverai/edited_results \
  --dataset_metadata_path /vast/users/zhenyu.xie/tungdt/code/silverai/edited_results/metadata_qwen_image_edit.with_prompt_emb.json \
  --data_file_keys "image,edit_image,prompt_emb,prompt_emb_mask" \
  --extra_inputs "edit_image" \
  --max_pixels 1048576 \
  --dataset_repeat 1 \
  --model_paths '[
    [
      "models/Qwen/Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00001-of-00005.safetensors",
      "models/Qwen/Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00002-of-00005.safetensors",
      "models/Qwen/Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00003-of-00005.safetensors",
      "models/Qwen/Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00004-of-00005.safetensors",
      "models/Qwen/Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00005-of-00005.safetensors"
    ],
    "models/Qwen/Qwen-Image-Edit-2509/vae/diffusion_pytorch_model.safetensors"
  ]' \
  --tokenizer_path "models/Qwen/Qwen-Image-Edit-2509/tokenizer" \
  --processor_path "models/Qwen/Qwen-Image-Edit-2509/processor" \
  --learning_rate 1e-4 \
  --num_epochs 20 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./outputs/train/Qwen-Image-Edit-2509_lora_r128_more_training" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1" \
  --lora_rank 128 \
  --use_gradient_checkpointing \
  --dataset_num_workers 8 \
  --find_unused_parameters
