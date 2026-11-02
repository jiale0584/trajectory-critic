"""QLoRA backbone plus a saved scalar score head (no vocabulary-sized LM logits)."""


def make_model(config, adapter=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError('Real critic training/inference requires an NVIDIA CUDA GPU; use training.tests for CPU acceptance.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This frozen recipe requires BF16 (Ampere or newer).')
    model = AutoModelForSequenceClassification.from_pretrained(
        config['model_name'], revision=config['revision'], num_labels=1,
        torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                              llm_int8_skip_modules=['score']),
        device_map={'': torch.cuda.current_device()}, attn_implementation='sdpa')
    model.config.pad_token_id = 151643
    model.config.use_cache = False
    # Match frozen embedding/norm dtypes between training and evaluation as well.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not bool(adapter),
                                           gradient_checkpointing_kwargs={'use_reentrant': False})
    if adapter:
        return PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return get_peft_model(model, LoraConfig(
        task_type='SEQ_CLS', r=config['lora_r'], lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'], bias='none', modules_to_save=['score'],
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
