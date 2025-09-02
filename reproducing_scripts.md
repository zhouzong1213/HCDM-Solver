# Reproduce Results

## Training

### Training on hypergraphs of the hyper_MaxCut problem

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# shellcheck disable=SC2155
export WANDB_RUN_ID=$(python -c "import wandb; print(wandb.util.generate_id())")
echo "WANDB_ID is $WANDB_RUN_ID"

python -u hcdm/train_hyper.py \
  --pro_mode "hyper_maxcut" \
  --wandb_logger_name "hyper_maxcut" \
  --do_train \
  --do_test \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "/your/storage/path/" \
  --training_split "your/normal_hyper_mis/train/*txt" \
  --training_split_label_dir "your/normal_hyper_mis/train_an/" \
  --validation_split "your/normal_hyper_mis/val/*txt" \
  --test_split "your/normal_hyper_mis/test/*txt" \
  --num_epochs 50 \
  --validation_examples 5 \
  --inference_diffusion_steps 1000 \
  --use_activation_checkpoint
```

### Training on hypergraphs of the normal_hyper_MIS problem

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# shellcheck disable=SC2155
export WANDB_RUN_ID=$(python -c "import wandb; print(wandb.util.generate_id())")
echo "WANDB_ID is $WANDB_RUN_ID"

python -u hcdm/train_hyper.py \
  --pro_mode "normal_hyper_mis" \
  --wandb_logger_name "normal_hyper_mis" \
  --do_train \
  --do_test \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "/your/storage/path/" \
  --training_split "your/normal_hyper_mis/train/*txt" \
  --training_split_label_dir "your/normal_hyper_mis/train_anmis/" \
  --validation_split "your/normal_hyper_mis/val/*txt" \
  --test_split "your/normal_hyper_mis/test/*txt" \
  --num_epochs 50 \
  --validation_examples 5 \
  --inference_diffusion_steps 1000 \
  --use_activation_checkpoint
```

### Training on hypergraphs of the strong_hyper_MIS problem

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# shellcheck disable=SC2155
export WANDB_RUN_ID=$(python -c "import wandb; print(wandb.util.generate_id())")
echo "WANDB_ID is $WANDB_RUN_ID"

python -u hcdm/train_hyper.py \
  --pro_mode "strong_hyper_mis" \
  --wandb_logger_name "strong_hyper_mis" \
  --do_train \
  --do_test \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "/your/storage/path/" \
  --training_split "your/strong_hyper_mis/train/*txt" \
  --training_split_label_dir "your/strong_hyper_mis/train_anmis/" \
  --validation_split "your/strong_hyper_mis/val/*txt" \
  --test_split "your/strong_hyper_mis/test/*txt" \
  --num_epochs 50 \
  --validation_examples 5 \
  --inference_diffusion_steps 1000 \
  --use_activation_checkpoint
```


## Evaluation

### Evaluation on hypergraphs / SATLIB graphs / ER graphs / WS graphs of the strong_hyper_MIS problem / MIS problem

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

python -u hcdm/train_hyper.py \
  --pro_mode "strong_hyper_mis" \
  --wandb_logger_name "strong_hyper_mis" \
  --do_test \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "/student/zyh/DIFUSCO-main-learn/" \
  --training_split "data/hypergraph_data/synthetic7_1w_real/train/*txt" \
  --training_split_label_dir "data/hypergraph_data/synthetic7_1w_real/train_anmis/" \
  --validation_split "data/hypergraph_data/synthetic7_1w_real/val/*txt" \
  --test_split "data/hypergraph_data/synthetic7_1w_real/test/*txt" \
  --num_epochs 50 \
  --validation_examples 0 \
  --inference_diffusion_steps 1000 \
  --ckpt_path "/student/zyh/DIFUSCO-main-learn/models/hyper_mis/a1vl71br/checkpoints/epoch=45-step=575000.ckpt" \
  --resume_weight_only
```
