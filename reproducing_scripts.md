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
  --training_split "your/hyper_maxcut/train/*txt" \
  --training_split_label_dir "your/hyper_maxcut/train_an/" \
  --validation_split "your/hyper_maxcut/val/*txt" \
  --test_split "your/hyper_maxcut/test/*txt" \
  --test_sample "your/hyper_maxcut/test_sample/" \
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
  --test_sample "your/normal_hyper_mis/test_sample/" \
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
  --test_sample "your/strong_hyper_mis/test_sample/" \
  --num_epochs 50 \
  --validation_examples 5 \
  --inference_diffusion_steps 1000 \
  --use_activation_checkpoint
```

## Evaluation

### Evaluation on hypergraphs / APS graphs and others of the hyper_MaxCut problem / MaxCut problem

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

python -u hcdm/train_hyper.py \
  --pro_mode "hyper_maxcut" \
  --wandb_logger_name "hyper_maxcut" \
  --do_test \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "/your/storage/path/" \
  --training_split "your/hyper_maxcut/train/*txt" \
  --training_split_label_dir "your/hyper_maxcut/train_an/" \
  --validation_split "your/hyper_maxcut/val/*txt" \
  --test_split "your/hyper_maxcut/test/*txt" \
  --test_sample "your/hyper_maxcut/test_sample/" \
  --num_epochs 50 \
  --validation_examples 0 \
  --inference_diffusion_steps 1000 \
  --ckpt_path "/your/hyper_maxcut/ckpt_path/last.ckpt" \
  --resume_weight_only
```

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
  --storage_path "/your/storage/path/" \
  --training_split "your/strong_hyper_mis/train/*txt" \
  --training_split_label_dir "your/strong_hyper_mis/train_anmis/" \
  --validation_split "your/strong_hyper_mis/val/*txt" \
  --test_split "your/strong_hyper_mis/test/*txt" \
  --test_sample "your/strong_hyper_mis/test_sample/" \
  --num_epochs 50 \
  --validation_examples 0 \
  --inference_diffusion_steps 1000 \
  --ckpt_path "/your/strong_hyper_mis/ckpt_path/last.ckpt" \
  --resume_weight_only
```

### Evaluation on hypergraphs of the normal_hyper_MIS problem

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

python -u hcdm/train_hyper.py \
  --pro_mode "normal_hyper_mis" \
  --wandb_logger_name "normal_hyper_mis" \
  --do_test \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "/your/storage/path/" \
  --training_split "your/normal_hyper_mis/train/*txt" \
  --training_split_label_dir "your/normal_hyper_mis/train_anmis/" \
  --validation_split "your/normal_hyper_mis/val/*txt" \
  --test_split "your/normal_hyper_mis/test/*txt" \
  --test_sample "your/normal_hyper_mis/test_sample/" \
  --num_epochs 50 \
  --validation_examples 0 \
  --inference_diffusion_steps 1000 \
  --ckpt_path "/your/normal_hyper_mis/ckpt_path/last.ckpt" \
  --resume_weight_only
```
