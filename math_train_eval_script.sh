export CKPT_DIR='./math_trained_models/llama2_7B_tera_r32'
export ADAPTER_NAME='tera'
export MODEL_NAME='meta-llama/Llama-2-7b-hf' # meta-llama/Llama-2-7b-hf meta-llama/Meta-Llama-3-8B
export MODEL_NAME_SHORT='Llama2-7b'
export INDIM=16
export OUTDIM=-1

# Finetuning
CUDA_VISIBLE_DEVICES=0 python finetune.py \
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
  --factor_dim_out $OUTDIM \
  --lora_r 32 \

# Evaluation
datasets=("AQuA" "SVAMP")
for dataset in "${datasets[@]}"; do
    echo "Eval adapter: $ADAPTER_NAME, model: $MODEL_NAME_SHORT, dataset: $dataset"
    CUDA_VISIBLE_DEVICES=0 python math_evaluate_batch_cache.py \
        --model $MODEL_NAME_SHORT \
        --adapter $ADAPTER_NAME \
        --dataset "$dataset" \
        --base_model $MODEL_NAME \
        --merge \
        --ckpt $CKPT_DIR
done

# Summarize results
python3 math_summary.py --ckpt $CKPT_DIR
