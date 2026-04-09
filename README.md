# TeRA: Vector-based Random Tensor Network for High-Rank Adaptation of Large Language Models

This is the official codebase for TeRA, which is accepted for **ACL 2026 main** 🎉. 

<p align="center">
  <img src="architecture.png" alt="Description" width="800">
</p>

In this work, we propose a vector-based random Tensor network for high-Rank Adaptation (TeRA), a novel PEFT method that achieves **high-rank** weight updates while retaining the **parameter efficiency** of vector-based PEFT adapters. This is achieved by parameterizing the tensorized weight update matrix as a Tucker-like tensor network (TN), whereby large randomly initialized factors are frozen and shared across layers, while only small layer-specific scaling vectors, formed by entries in diagonal factor matrices, are trained.

$$\Delta \mathcal{W} = \mathcal{G} \times_1 \text{diag}(\mathbf{d}^{(1)}) \times_2 \text{diag}(\mathbf{d}^{(2)}) \times_3 \cdots \times_N \text{diag}(\mathbf{d}^{(N)}) \times_1 \mathbf{A}^{(1)} \times_2 \mathbf{A}^{(2)} \times_3 \cdots \times_N \mathbf{A}^{(N)}.$$

$$\mathbf{W}_{\text{final}} = \mathbf{W}_0 + \text{Unfold} \{\Delta \mathcal{W} \}.$$

In the main equation above, 
- ❄️ $\mathbf{A}^{(i)}$ are randomly initialized, frozen, and shared across all layers.
- ❄️ $\mathcal{G}$ is a small, frozen Tucker core tensor shared across all layers.
- 🔥 $\text{diag}(\mathbf{d}^{(i)})$ are trainable diagonal matrices, with a distinct one assigned to each fine-tuned matrix.
- $\text{Unfold}(\cdot)$ (matricization) is an operator to reshape a higher order tensor to a matrix.



## Quick Start

### 1) Environment setup

```bash
conda env create -f env.yml
conda activate tera
```

### 2) Data Link

After downloading the data, put them inside ```data_file``` folder.
- Commonsense: [Google drive link from HiRA](https://drive.google.com/file/d/1S_tsqJ8zC_L6fJ4bIQKRf0PUDwNV46HE/view?usp=sharing) or manually from [LLM-Adapter repo](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/ft-training_set/commonsense_170k.json).
- ConvAI2: [Google drive link from HiRA](https://drive.google.com/file/d/1S_tsqJ8zC_L6fJ4bIQKRf0PUDwNV46HE/view?usp=sharing). The data is inside ```convai2/``` folder.
- Math: [LLM-Adapter repo](https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/ft-training_set/math_10k.json).

### 3) Run a TeRA training job

Commonsense benchmark:

```bash
python train_tera.py \
--peft_type=tera \
--model=meta-llama/Llama-2-7b-hf \
--d_initial=1 \
--factor_dim_in=4096 \
--factor_dim_out=8 \
--enable_grad_ckpt --epoch=3 --lr=1e-3 --batch=32 \
--dataset=common_170k --seed=73 \
--warmup=100 --eval_strategy=steps --eval_steps=80 \
--output_folder=results_tera --target_modules=q_proj,v_proj
```

ConvAI2: the training script is the same as commonsense benchmark, except ```--dataset=convai2```.

Maths:
```bash
export CKPT_DIR='./math_trained_models/llama2_7B_tera'
export ADAPTER_NAME='tera'
export MODEL_NAME='meta-llama/Llama-2-7b-hf' # meta-llama/Llama-2-7b-hf or meta-llama/Meta-Llama-3-8B
export MODEL_NAME_SHORT='Llama2-7b'
export INDIM=16
export OUTDIM=-1

CUDA_VISIBLE_DEVICES=0 python math_finetune.py \
  --base_model $MODEL_NAME \
  --data_path 'data_file/math/math_10k.json' \
  --output_dir $CKPT_DIR \
  --batch_size 16 \
  --micro_batch_size 4 \
  --num_epochs 3 \
  --lora_dropout 0 \
  --learning_rate 3e-4 \
  --cutoff_len 256 \
  --val_set_size 120 \
  --adapter_name $ADAPTER_NAME \
  --factor_dim_in $INDIM \
  --factor_dim_out $OUTDIM
```

Training outputs are written to a timestamped directory under results_tera.

### 4) Evaluate a trained checkpoint

Commonsense benchmark evaluation:

```bash
python train_tera.py --merge --dataset arcc --batch 16 --output_folder temp --ckpt <CKPT_PATH> --beam_size 4
python eval_commonsense.py --eval_folder_path <CKPT_PATH>
```

ConvAI2 evaluation:

```bash
python train_tera.py --merge --dataset convai2 --batch 16 --output_folder temp --ckpt <CKPT_PATH> --beam_size 4
python evaluate_convai2.py --path <CKPT_PATH>
```

Maths evaluation (after math fine-tuning):

```bash
python math_evaluate_batch_cache.py \
	--model Llama2-7b \
	--adapter tera \
	--dataset AQuA \
	--base_model meta-llama/Llama-2-7b-hf \
	--merge \
	--ckpt <MATH_CKPT_PATH>
```

## Repository Layout

- train_tera.py: main training and inference entrypoint for TeRA and adapter baselines
- math_finetune.py: math-focused fine-tuning script
- eval_commonsense.py: commonsense accuracy aggregation
- evaluate_convai2.py: ConvAI2 metrics (BLEU, BERTScore, METEOR, ROUGE-L)
- math_evaluate_batch_cache.py: math benchmark inference/evaluation
- train_eval_script.sh, math_train_eval_script.sh: reproducible shell examples

## GPU memory requirement
TeRA requires 1 GPU with at least 48GB VRAM to run. It has been tested on NVIDIA A40 (48GB) and A100 (80GB).

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{tera_acl_2026,
    title={TeRA: Vector-based Random Tensor Network for High-Rank Adaptation of Large Language Models},
    author={Gu, Yuxuan* and Zhou, Wuyang* and Iacovides, Giorgos and Mandic, Danilo},
    booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
    year={2026}
}
```

## Acknowledgements

We gratefully acknowledge the use of code from the following projects:
- [HiRA](https://github.com/hqsiswiliam/hira)
- [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters)
- [HuggingFace PEFT](https://github.com/huggingface/peft)