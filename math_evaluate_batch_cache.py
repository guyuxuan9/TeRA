import os
import sys
import json
import re
import argparse
import glob

import torch
from torch.utils.data import DataLoader
from transformers import GenerationConfig, AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer
from tqdm import tqdm

# Ensure CUDA is used
assert torch.cuda.is_available(), "CUDA is required for this script."
device = "cuda"

# Pre-compile regex patterns for answer extraction
NUMBER_RE = re.compile(r'-?\d+\.?\d*')
LETTER_RE = re.compile(r'[A-E]')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['AddSub', 'MultiArith', 'SingleEq', 'gsm8k', 'AQuA', 'SVAMP'], required=True)
    parser.add_argument('--model', choices=['LLaMA-7B', 'BLOOM-7B', 'GPT-j-6B', 'Llama2-7b', 'Llama3-8b'], required=True)
    parser.add_argument('--adapter', choices=['lora', 'dora', 'vera', 'hira', 'fft', "tera"], required=True)
    parser.add_argument('--base_model', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--load_8bit', action='store_true', default=False)
    parser.add_argument('--merge', action='store_true', default=False)
    parser.add_argument('--unload', action='store_true', default=False)
    return parser.parse_args()


def generate_prompt(instruction, inp=None):
    if inp:
        return f"""
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{inp}

### Response:
"""
    return f"""
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""


def load_data(dataset_name):
    path = f'data_file/llm_adapt/{dataset_name}/test.json'
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return json.load(open(path, 'r'))


def load_model(args):
    # Initialize tokenizer
    if args.model == 'LLaMA-7B':
        tokenizer = LlamaTokenizer.from_pretrained(args.base_model, use_fast=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)

    # Enforce left-padding for decoder-only models
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        load_in_8bit=args.load_8bit,
        device_map='auto',
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    
    checkpoint_path = glob.glob(f'{args.ckpt}/checkpoint-*')[-1]
    print(f'loading adapter weight from {checkpoint_path} (For inference)!!!!!')
    
    if args.adapter == 'hira':
        print('Loading HiRA model....')
        from hira import LoraConfig, get_peft_model
        
        with open(f"{checkpoint_path}/adapter_config.json", "r") as f:
            adapter_cfg = json.load(f)
        lora_r = adapter_cfg.get("r_ab", 8)
        config = LoraConfig(scale_ab=1.0,
                            r_ab=lora_r,
                            target_modules=["q_proj", "v_proj"],
                            bias="none",
                            task_type="CAUSAL_LM"
                        )
        model = get_peft_model(model, config)
        model.load_adapter(checkpoint_path, model.active_adapter)
        # model.save_pretrained("loaded_llama2_model/")
    elif args.adapter == 'tera':
        from peft_local import PeftModel
        model = PeftModel.from_pretrained(
            model,
            checkpoint_path,
            torch_dtype=torch.float16,
        )
        # model.save_pretrained('loaded_model')
    elif args.adapter == 'fft':
        print('loading local checkpoint...')
        model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        device_map='auto',
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        trust_remote_code=True,
    )
    else: # vera, lora, dora, mora, prompt_tuning, p_tuning
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model,
            checkpoint_path
        )
        
    if args.merge and args.adapter.lower() != 'hira' and args.adapter != 'fft' and args.adapter != 'prompt_tuning' and args.adapter != 'p_tuning':
        print('Merging the adapter...')
        model = model.merge_and_unload()
        
        ####
        for name, param in model.named_parameters():
            if param.dtype != torch.float16:
                param.data = param.data.half()

        # count = 0
        # for name, param in model.named_parameters():
        #     print(f"{count+1:>2}) {name}: {param.dtype}")
        #     count += 1
        #     if count == 15:
        #         break
        ####
    elif args.unload and args.adapter.lower() != 'hira':
        print('Unloading the adapter. Return the pretrained model...')
        model = model.unload()

    model.eval()
    model.to(device)
    return tokenizer, model


class InstructionDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        instruction = item.get('instruction', '')
        inp = item.get('input', None)
        prompt = generate_prompt(instruction, inp)
        return prompt, idx


def collate_fn(batch):
    prompts, idxs = zip(*batch)
    encodings = tokenizer(
        list(prompts),
        return_tensors='pt',
        padding=True,
        truncation=False,
    )
    return (
        encodings.input_ids.to(device),
        encodings.attention_mask.to(device),
        torch.tensor(idxs, dtype=torch.long)
    )


def extract_answer_number(label, text):
    text_clean = text.replace(',', '')
    nums = NUMBER_RE.findall(text_clean)
    if not nums:
        return float('inf')
    return float(nums[-1])


def extract_answer_letter(text):
    match = LETTER_RE.search(text)
    return match.group(0) if match else ''


def main():
    args = parse_args()
    data = load_data(args.dataset)

    # Setup output path
    save_file = f"{args.ckpt}/{args.model}-{args.adapter}-{args.dataset}.json"
    if os.path.exists(save_file):
        print(f"File '{save_file}' already exists. Exiting.")
        sys.exit(0)

    global tokenizer  # needed in collate_fn
    tokenizer, model = load_model(args)

    # Generation config — enable caching for speed
    gen_config = GenerationConfig(
        num_beams=4,
        max_new_tokens=256,
        use_cache=True,
    )

    # DataLoader for batched inference
    loader = DataLoader(
        InstructionDataset(data),
        batch_size=16,
        collate_fn=collate_fn,
    )

    total = len(data)
    correct = 0
    results = []
    pbar = tqdm(total=total)

    for input_ids, attention_mask, idxs in loader:
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_config,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=False)

        for i, seq in enumerate(decoded):
            idx = idxs[i].item()
            item = data[idx]
            # Split off the response
            resp = seq.split('### Response:')[-1].strip()

            if args.dataset.lower() == 'aqua':
                pred = extract_answer_letter(resp)
                flag = (pred == item.get('answer'))
            else:
                actual = float(item.get('answer'))
                pred = extract_answer_number(item.get('answer'), resp)
                flag = abs(actual - pred) <= 1e-3

            if flag:
                correct += 1
            results.append({**item, 'output_pred': resp, 'pred': pred, 'flag': flag})

        pbar.update(len(idxs))
    pbar.close()

    accuracy = correct / total if total > 0 else 0.0
    out = {
        'metadata': {'total': total, 'correct': correct, 'accuracy': accuracy},
        'data': results
    }
    with open(save_file, 'w') as f:
        json.dump(out, f, indent=4)

    print(f"\nTest finished. Final accuracy: {correct}/{total} = {accuracy:.4f}")


if __name__ == '__main__':
    main()