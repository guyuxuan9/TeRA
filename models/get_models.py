import os
import glob
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_tokenizer(model_name="facebook/opt-1.3b"):
    return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def get_models(model_name="facebook/opt-1.3b", enable_checkpoint=False):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        # device_map='auto',
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, low_cpu_mem_usage=True
    )

    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    return model, tokenizer


def get_fft_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16):
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        #         device_map='auto',
        **load_params,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    print_trainable_parameters(model)
    return model, tokenizer, None

def get_pretrained_models(model_name="facebook/opt-1.3b", load_bit=16):
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        #         device_map='auto',
        **load_params,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)

    model.enable_input_require_grads()

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x): return super().forward(x).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    print_trainable_parameters(model)
    return model, tokenizer

def get_hira_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16,
                    r_ab=16, target_modules=None, init_a='kaiming',
                    init_b='zero', train_ab='yy',
                    rand_R=False,
                    skip_connection=False,
                    sign=False,
                    constant=1):
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        #         device_map='auto',
        **load_params,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x): return super().forward(x).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    from hira import LoraConfig, get_peft_model
    if target_modules is not None:
        target_modules = target_modules.split(',')
    else:
        target_modules = ["q_proj", "v_proj"]
    _train_ab = [True, True]
    for idx, char in enumerate(train_ab):
        _train_ab[idx] = (char == 'y')
    config = LoraConfig(
        rand_R=rand_R,
        skip_connection=skip_connection,
        scale_ab=1.0,
        r_ab=r_ab,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
        init_a=init_a,
        init_b=init_b,
        train_a=_train_ab[0],
        train_b=_train_ab[1],
    )

    model = get_peft_model(model, config)
    print_trainable_parameters(model)
    return model, tokenizer, config

def get_vera_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16,
                    r_ab=16, target_modules=None, ckpt=None):

    from peft_local import VeraConfig, get_peft_model
    
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        #         device_map='auto',
        **load_params,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x): return super().forward(x).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    if target_modules is not None:
        target_modules = target_modules.split(',')
    else:
        target_modules = ["q_proj", "v_proj"]

    config = VeraConfig(r=r_ab,
                        target_modules=target_modules,
                        vera_dropout=0,
                        bias="none",
                        task_type="CAUSAL_LM")
    
    print(f'Debug loading vera model!!!!!')
    model = get_peft_model(model, config)
    
    if ckpt is not None:
        checkpoint_paths = glob.glob(f'{ckpt}/checkpoint-*')[-1]
        print(f'loading vera model from checkpoint {checkpoint_paths} (For inference)!!!!!')
        from safetensors.torch import load_file
        adapter_weights = load_file(f"{checkpoint_paths}/adapter_model.safetensors")        
        new_adapter_weights = {}
        for k, v in adapter_weights.items():
            new_k = k.replace("vera_lambda_b", "vera_lambda_b.default")
            new_k = new_k.replace("vera_lambda_d", "vera_lambda_d.default")
            new_k = new_k.replace("vera_A", "vera_A.default")
            new_k = new_k.replace("vera_B", "vera_B.default")
            new_adapter_weights[new_k] = v

        model.load_state_dict(new_adapter_weights, strict=False)

    print_trainable_parameters(model)
    return model, tokenizer, config

def get_lora_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16,
                    r_ab=16, target_modules=None, ckpt=None, use_dora=False, pissa_init=False):

    from peft import LoraConfig, get_peft_model, PeftModel
    
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        #         device_map='auto',
        **load_params,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x): return super().forward(x).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    if target_modules is not None:
        target_modules = target_modules.split(',')
    else:
        target_modules = ["q_proj", "v_proj"]

    print(f'Setting lora config. use_dora={use_dora}, pissa_init={pissa_init}')
    config = LoraConfig(r=r_ab,
                        target_modules=target_modules,
                        lora_dropout=0,
                        bias="none",
                        use_dora=use_dora,
                        init_lora_weights="pissa_niter_4" if pissa_init else True,
                        task_type="CAUSAL_LM")
    
    if ckpt is not None: # inference
        checkpoint_path = glob.glob(f'{ckpt}/checkpoint-*')[-1]
        print(f'loading lora model from checkpoint {checkpoint_path} (For inference)!!!!!')
        model = PeftModel.from_pretrained(model, checkpoint_path)
    else: # Training
        print(f'Debug loading lora model!!!!!')
        model = get_peft_model(model, config)

    print_trainable_parameters(model)
    return model, tokenizer, config

def get_tera_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=16,
                    d_initial=0.1, factor_dim_in=8, factor_dim_out=8, target_modules=None, ckpt=None):

    from peft_local import TeraConfig, get_peft_model
    
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        #         device_map='auto',
        **load_params,
    )
    print("get_tera_models", model)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x): return super().forward(x).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    if target_modules is not None:
        target_modules = target_modules.split(',')
    else:
        target_modules = ["q_proj", "v_proj"]

    config = TeraConfig(target_modules=target_modules,
                              tera_dropout=0,
                              d_initial=d_initial,
                              factor_dim_in=factor_dim_in,
                              factor_dim_out=factor_dim_out,
                              bias="none",
                              task_type="CAUSAL_LM"
                              )
    
    print(f'loading Tera model from initial state (For training)!!!!!')
    model = get_peft_model(model, config)
    
    if ckpt is not None:
        checkpoint_paths = glob.glob(f'{ckpt}/checkpoint-*')[-1]
        print(f'loading Tera model from checkpoint {checkpoint_paths} (For inference)!!!!!')
        from safetensors.torch import load_file
        adapter_weights = load_file(f"{checkpoint_paths}/adapter_model.safetensors")
        new_adapter_weights = {}
        for k, v in adapter_weights.items():
            new_k = k.replace("Tera_lambda_out.", "Tera_lambda_out.default.")
            new_k = new_k.replace("Tera_lambda_in.", "Tera_lambda_in.default.")
            new_k = new_k.replace("Tera_core", "Tera_core.default")
            new_k = new_k.replace("Tera_in", "Tera_in.default")
            new_k = new_k.replace("Tera_out", "Tera_out.default")
            new_adapter_weights[new_k] = v

        model.load_state_dict(new_adapter_weights, strict=False)

    print_trainable_parameters(model)
    return model, tokenizer, config

def get_prefix_tuning_models(model_name="facebook/opt-1.3b", enable_checkpoint=False, load_bit=8, virtual_tokens=8):
    load_params = {}
    if load_bit == 16:
        load_params = {'torch_dtype': torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=(load_bit == 8),
        **load_params,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    for param in model.parameters():
        param.requires_grad = False  # freeze the model - train adapters later
        if param.ndim == 1:
            # cast the small parameters (e.g. layernorm) to fp32 for stability
            param.data = param.data.to(torch.float32)
    if enable_checkpoint:
        model.gradient_checkpointing_enable()  # reduce number of stored activations
    model.enable_input_require_grads()

    class CastOutputToFloat(nn.Sequential):
        def forward(self, x): return super().forward(x).to(torch.float32)

    model.lm_head = CastOutputToFloat(model.lm_head)

    from peft import PrefixTuningConfig, get_peft_model

    config = PrefixTuningConfig(
        num_virtual_tokens=virtual_tokens,
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, config)
    print_trainable_parameters(model)
    return model, tokenizer, config


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )
    return {"trainable": trainable_params, "all": all_param, "trainable%": 100 * trainable_params / all_param}
