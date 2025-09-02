"""The handler for training and evaluation."""

import os
from argparse import ArgumentParser
import torch
import wandb
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.utilities import rank_zero_info
from pl_hyper_model import HYPERModel
import time
import  numpy as np

# os.environ["WANDB_API_KEY"] = 'xxxx'
os.environ["WANDB_MODE"] = "offline"
# wandb.login(key='xxxx')

def find_valid_checkpoint(checkpoint_paths):
    for path in checkpoint_paths:
        if os.path.isfile(path):
            return path
    return None

def arg_parser():
  parser = ArgumentParser(description='Train a Pytorch-Lightning diffusion model on a hypergraph dataset.')
  parser.add_argument('--storage_path', type=str, required=True)
  parser.add_argument('--training_split', type=str, required=True)
  parser.add_argument('--training_split_label_dir', type=str, required=True)
  parser.add_argument('--validation_split', type=str, required=True)
  parser.add_argument('--test_split', type=str, required=True)
  parser.add_argument('--test_sample', type=str, required=True)

  parser.add_argument('--validation_examples', type=int, default=5)
  parser.add_argument('--num_epochs', type=int, default=50)
  parser.add_argument('--learning_rate', type=float, default=2e-4)
  parser.add_argument('--weight_decay', type=float, default=1e-4)
  parser.add_argument('--lr_scheduler', type=str, default='cosine-decay')

  parser.add_argument('--num_workers', type=int, default=16)
  parser.add_argument('--fp16', action='store_true')
  parser.add_argument('--use_activation_checkpoint', action='store_true')
  parser.add_argument('--diffusion_steps', type=int, default=1000)
  parser.add_argument('--inference_diffusion_steps', type=int, default=1000)
  parser.add_argument('--inference_trick', type=str, default="ddim")

  parser.add_argument('--n_layers', type=int, default=12)
  parser.add_argument('--hidden_dim', type=int, default=256)
  parser.add_argument('--dropout', type=int, default=0.5)
  parser.add_argument('--in_ch', type=int, default=256)
  parser.add_argument('--n_hid', type=int, default=512)
  parser.add_argument('--o_hid', type=int, default=256)

  parser.add_argument('--sparse_factor', type=int, default=50)
  parser.add_argument('--aggregation', type=str, default='mean')
  parser.add_argument('--global_step', type=int, default=0)

  parser.add_argument('--project_name', type=str, default='hyper_mis_diffusion')
  parser.add_argument('--wandb_entity', type=str, default=None)
  parser.add_argument('--wandb_logger_name', type=str, default='hyper_mis')
  parser.add_argument("--resume_id", type=str, default=None, help="Resume training on wandb.")
  parser.add_argument('--resume_weight_only', action='store_true')

  parser.add_argument("--t", type=float, help="Initial temperature of SA", default=0.3)
  parser.add_argument("--N_realize", type=int, help="", default=1)
  parser.add_argument("--Niter_h", type=int, help="", default=1)
  parser.add_argument("--K", type=int, help="", default=1)
  parser.add_argument("--hyper", action="store_true", default=True, help="是不是超边")
  parser.add_argument("--inc", type=float, help="", default=1.1)
  parser.add_argument("--pro_mode", type=str, help="Which data should be solved", default='strong_hyper_mis')  # hyper_maxcut\normal_hyper_mis\strong_hyper_mis

  parser.add_argument('--ckpt_path', type=str, default=None)
  parser.add_argument('--do_train', action='store_true')
  parser.add_argument('--do_test', action='store_true')
  parser.add_argument('--do_sa_only', action='store_true')
  parser.add_argument('--do_valid_only', action='store_true')

  args = parser.parse_args()
  return args

def main(args):

  seed = 3407
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  np.random.seed(seed)

  epochs = args.num_epochs
  project_name = args.project_name
  model_class = HYPERModel
  model = model_class(param_args=args)

  wandb_id = os.getenv("WANDB_RUN_ID") or wandb.util.generate_id()
  wandb_logger = WandbLogger(
      name=args.wandb_logger_name,
      project=project_name,
      entity=args.wandb_entity,
      save_dir=os.path.join(args.storage_path, f'models'),
      id=args.resume_id or wandb_id,
  )
  rank_zero_info(f"Logging to {wandb_logger.save_dir}/{wandb_logger.name}/{wandb_logger.version}")

  checkpoint_callback = ModelCheckpoint(
      monitor='val/solved_cost', mode='max',
      save_top_k=3, save_last=True,
      dirpath=os.path.join(wandb_logger.save_dir,
                           args.wandb_logger_name,
                           wandb_logger._id,
                           'checkpoints'),
  )
  lr_callback = LearningRateMonitor(logging_interval='step')

  trainer = Trainer(
      accelerator="auto",
      devices=torch.cuda.device_count() if torch.cuda.is_available() else None,
      max_epochs=epochs,
      callbacks=[TQDMProgressBar(refresh_rate=20), checkpoint_callback, lr_callback],
      logger=wandb_logger,
      check_val_every_n_epoch=1,
      strategy=DDPStrategy(static_graph=True),
      precision=16 if args.fp16 else 32,
      )

  rank_zero_info(
      f"{'-' * 100}\n"
      f"{str(model.model)}\n"
      f"{'-' * 100}\n"
  )

  ckpt_path = args.ckpt_path

  if args.do_train:
    if args.resume_weight_only:
      model = model_class.load_from_checkpoint(ckpt_path, param_args=args)
      trainer.fit(model)
    else:
      trainer.fit(model, ckpt_path=ckpt_path)

    if args.do_test:
      trainer.test(ckpt_path=checkpoint_callback.best_model_path)

  elif args.do_test:
    start_time = time.time()
    trainer.test(model, ckpt_path=ckpt_path)
    end_time = time.time()
    testing_time = end_time - start_time
    print(f"Testing time: {testing_time}")
  trainer.logger.finalize("success")

if __name__ == '__main__':
  args = arg_parser()
  main(args)