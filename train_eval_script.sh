#------------------  common_170k ------------------------##
# Fintuning
train_log="train_output_llama3_tera_rin4096_rout8_1e-3_common_170k.log"
python train_tera.py \
--peft_type=tera \
--model=meta-llama/Llama-2-7b-hf \
--d_initial=1 \
--factor_dim_in=4096 \
--factor_dim_out=8 \
--enable_grad_ckpt --epoch=3 --lr=1e-3 --batch=36 \
--dataset=common_170k --seed=73 \
--warmup=100 --eval_strategy=steps --eval_steps=80 \
--output_folder=results_tera --target_modules=q_proj,v_proj \
| tee "$train_log"

# Evaluation
path=$(grep "^OUTPUT_DIR_FOR_BASH=" "$train_log" | cut -d'=' -f2-)
datasets=("arcc" "arce" "siqa" "obqa" "winog" "boolq" "hellas" "piqa")
for dataset in "${datasets[@]}"; do
  CUDA_VISIBLE_DEVICES=0 python train_tera.py \
    --dataset="$dataset" \
    --batch=16 \
    --output_folder=temp \
    --ckpt="$path" \
    --merge \
    --beam_size=4
done

# Summarize results
python3 eval_commonsense.py --eval_folder_path="$path"
rm -f "$train_log"


#------------------  convai2 ------------------------##
# Fintuning
train_log="train_output_llama3_tera_rin4_rout4096_1e-3_convai2.log"
python train_tera.py \
--peft_type=tera \
--model=meta-llama/Meta-Llama-3-8B \
--d_initial=1 \
--factor_dim_in=4 \
--factor_dim_out=4096 \
--enable_grad_ckpt --epoch=1 --lr=1e-3 --batch=32 \
--dataset=convai2 --seed=36 \
--warmup=100 --eval_strategy=steps --eval_steps=80 \
--output_folder=results_tera --target_modules=q_proj,v_proj \
| tee "$train_log"

# Evaluation
path=$(grep "^OUTPUT_DIR_FOR_BASH=" "$train_log" | cut -d'=' -f2-)
dataset="convai2"
CUDA_VISIBLE_DEVICES=0 python train_hira.py \
  --dataset="$dataset" \
  --batch=16 \
  --output_folder=temp \
  --ckpt="$path" \
  --merge \
  --beam_size=4

# Summarize results
python3 evaluate_convai2.py --path="$path"
rm -f "$train_log"
