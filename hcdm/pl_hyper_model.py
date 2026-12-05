"""Lightning module for training the HCDM HYPER model."""

import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data
from co_datasets.hyper_dataset import HYPERDataset
from utils.diffusion_schedulers_hyper import InferenceSchedule
from pl_meta_model_hyper import COMetaModel
from solvers.sa_test import SASolver


class HYPERModel(COMetaModel):
  def __init__(self,
               param_args=None):
    super(HYPERModel, self).__init__(param_args=param_args, node_feature_only=True)

    data_label_dir = None
    if self.args.training_split_label_dir is not None:
      data_label_dir = os.path.join(self.args.storage_path, self.args.training_split_label_dir)

    self.train_dataset = HYPERDataset(
        data_file=os.path.join(self.args.storage_path, self.args.training_split),
        data_label_dir=data_label_dir,
        pro_mode=self.args.pro_mode,
    )

    self.test_dataset = HYPERDataset(
        data_file=os.path.join(self.args.storage_path, self.args.test_split),
        pro_mode=self.args.pro_mode,
    )

    self.validation_dataset = HYPERDataset(
        data_file=os.path.join(self.args.storage_path, self.args.validation_split),
        pro_mode=self.args.pro_mode,
    )

  def forward(self, x, t, G, edge_index):
    return self.model(x, t, G, edge_index=edge_index)

  def training_step_now(self, batch, batch_idx):
    _, graph_data, point_indicator = batch
    node_labels = graph_data.x
    edge_index = graph_data.edge_index
    device = node_labels.device
    G = graph_data.G

    target_solution = node_labels

    node_labels = node_labels.float() * 2 - 1
    node_labels = node_labels * (1.0 + 0.05 * torch.rand_like(node_labels))
    node_labels = node_labels.unsqueeze(1).unsqueeze(1)

    unique_t = np.random.choice(np.arange(1, self.diffusion.T + 1), size=5, replace=False)
    loss = 0
    hyperedges = graph_data.hyperedge_index.to(device=device, dtype=torch.long)
    hyperedges = hyperedges[(hyperedges >= 0).any(dim=1)]
    if hyperedges.size(0) == 0:
        raise ValueError("The objective-based loss requires at least one hyperedge.")

    valid = hyperedges >= 0
    edge_nodes = hyperedges.masked_fill(~valid, 0)
    for t in unique_t:
      t = torch.tensor(t).long()
      t = t.unsqueeze(0)
      t = t.repeat_interleave(point_indicator.reshape(-1).cpu(), dim=0).numpy()
      xt, epsilon, atbar = self.diffusion.sample(node_labels, t)
      t = torch.from_numpy(t).float()
      t = t.reshape(-1)
      xtt = xt
      xt = xt.reshape(-1)
      edge_index = edge_index.to(device).reshape(2, -1)
      epsilon = epsilon.reshape(-1)

      epsilon_pred = self.forward(
          xt.float().to(device),
          t.float().to(device),
          G.float().to(device),
          edge_index,
      )

      epsilon_predd = epsilon_pred.unsqueeze(1)
      epsilon_pred = epsilon_pred.squeeze(1)

      loss0 = F.mse_loss(epsilon_pred, epsilon.float())

      # predict_labels = self.diffusion.predict_x0(xtt, epsilon_predd, atbar)
      # predict_labels = predict_labels.reshape(-1)
      # predict_labels = predict_labels.detach().cpu().numpy()

      # hyperedge_index = graph_data.hyperedge_index
      # hyperedge_index = hyperedge_index.to(node_labels.device)
      # hyperedge_index_np = hyperedge_index.cpu().numpy()
      # filtered_edges = []
      # for edge in hyperedge_index_np:
      #   filtered_edge = edge[edge != -1]
      #   if len(filtered_edge) > 0:
      #     filtered_edges.append(filtered_edge)
      # solver = SASolver(t=self.args.t, N_realize=self.args.N_realize, Niter_h=self.args.Niter_h,
      #                   hyper=self.args.hyper, pro_mode=self.args.pro_mode, K=self.args.K, inc=self.args.inc,
      #                   storage_path=self.args.storage_path, test_sample=self.args.test_sample)
      # loss2 = solver.solve_train(predict_labels, filtered_edges, target_solution)
      # loss22 = torch.tensor(loss2, dtype=torch.float)
      # loss22 = 0.01 * loss22
      # loss = loss + loss0 + loss22

      z0_hat = self.diffusion.predict_x0(xtt, epsilon_predd, atbar)
      z0_hat = z0_hat.reshape(-1).float()
      p = z0_hat.sigmoid()
      edge_p = p[edge_nodes]
      mode = self.args.pro_mode
      
      if mode == "hyper_maxcut":                         # Eq. (6a)
          all_one = edge_p.masked_fill(~valid, 1.0).prod(dim=1)
          edge_q = (-z0_hat).sigmoid()[edge_nodes]
          all_zero = edge_q.masked_fill(~valid, 1.0).prod(dim=1)
          loss2 = (all_one + all_zero).mean()
      elif mode == "normal_hyper_mis":                    # Eq. (6b)
          all_one = edge_p.masked_fill(~valid, 1.0).prod(dim=1)
          loss2 = -p.mean() + all_one.mean()
      elif mode == "strong_hyper_mis":                    # Eq. (6c)
          selected = edge_p.masked_fill(~valid, 0.0)
          ordered_pairs = selected.sum(dim=1).square() - selected.square().sum(dim=1)
          loss2 = -p.mean() + ordered_pairs.mean()
      else:
          raise ValueError(f"Unsupported objective mode: {mode}")
      
      loss = loss + loss0 + 0.01 * loss2

    self.log("train/loss", loss)
    return loss

  def training_step(self, batch, batch_idx):
    return self.training_step_now(batch, batch_idx)

  def denoise_step(self, xt, t, device, G, edge_index=None, target_t=None):
    with torch.no_grad():
      t = torch.from_numpy(t).view(1)
      pred = self.forward(
          xt.float().to(device),
          t.float().to(device),
          G.float().to(device),
          edge_index.long().to(device) if edge_index is not None else None,
      )
      pred = pred.squeeze(1)
      xt = self.posterior(target_t, t, pred, xt)
      return xt

  def test_step(self, batch, batch_idx, draw=False, split='test'):
    device = batch[-1].device

    real_batch_idx, graph_data, point_indicator = batch
    node_labels = graph_data.x
    edge_index = graph_data.edge_index
    hyperedge_index = graph_data.hyperedge_index
    G = graph_data.G

    edge_index = edge_index.to(node_labels.device).reshape(2, -1)
    hyperedge_index = hyperedge_index.to(node_labels.device)
    num_nodes_hyperadj = len(node_labels)
    filtered_edges = []
    hyperedge_index_np = hyperedge_index.cpu().numpy()

    for edge in hyperedge_index_np:
      filtered_edge = edge[edge != -1]
      if len(filtered_edge) > 0:
        filtered_edges.append(filtered_edge)
    if self.args.do_sa_only:
      base_file_name = graph_data.base_name
      solver = SASolver(t = self.args.t, N_realize = self.args.N_realize, Niter_h = self.args.Niter_h,
                        hyper = self.args.hyper,pro_mode = self.args.pro_mode, K = self.args.K, inc = self.args.inc,
                        storage_path = self.args.storage_path, test_sample = self.args.test_sample)
      predict_labels = {i + 1: np.random.choice([0, 1]) for i in range(num_nodes_hyperadj)}
      solver.solve_sa_only(predict_labels, filtered_edges, base_file_name)
    else:
      solver = SASolver(t=self.args.t, N_realize=self.args.N_realize, Niter_h=self.args.Niter_h,
                        hyper=self.args.hyper, pro_mode=self.args.pro_mode, K=self.args.K, inc=self.args.inc,
                        storage_path = self.args.storage_path, test_sample = self.args.test_sample)

      for _ in range(1):
        xt = torch.randn_like(node_labels.float())
        xt.requires_grad = True
        xt = xt.reshape(-1)
        steps = self.args.inference_diffusion_steps
        time_schedule=InferenceSchedule(T=self.diffusion.T, inference_T=steps)

        for i in range(steps):
          t1, t2 = time_schedule(i)
          t1 = np.array([t1 for _ in range(1)]).astype(int)
          t2 = np.array([t2 for _ in range(1)]).astype(int)

          xt = self.denoise_step(
              xt, t1, device, G, edge_index, target_t=t2)
        predict_labels = xt.float().cpu().detach().numpy() * 0.5 + 0.5

        if self.args.pro_mode == "hyper_maxcut":
          middle_size = solver.solve_mid(predict_labels, filtered_edges)
          # best_size = solver.solve_test(predict_labels, filtered_edges)
          print("middle_cut_size:", middle_size)
          # print("best_cut_size:", best_size)
        elif self.args.pro_mode in ["normal_hyper_mis", "strong_hyper_mis"]:
          if split == 'test':
            best_size = solver.solve_test_mid(predict_labels, filtered_edges)
            print("best_mis_size:", best_size)

            print(f"diffusion_independent_count: {solver.mid_independent_count}")
            print(f"SA_independent_count: {solver.best_independent_count}")
            print(f"greedy_independent_count: {solver.valid_mis_count}")
          elif split == 'val':
            middle_size = solver.solve_mid(predict_labels, filtered_edges)
            best_size = solver.solve_test(predict_labels, filtered_edges)
            print("middle_mis_size:", middle_size)
            print("best_mis_size:", best_size)
          metrics = {
            "result": best_size
          }
        else:
          print("wrong with test pro_mode!")

      if self.args.pro_mode == "hyper_maxcut":
        metrics = {
              "difu_result": middle_size,
              # "SA_result": best_size
        }
      elif self.args.pro_mode in ["normal_hyper_mis", "strong_hyper_mis"]:
        metrics = {
              # "difu_result": middle_size,
              "SA_result": best_size
        }
      for k, v in metrics.items():
        self.log(k, v, on_epoch=True, sync_dist=True)
      if self.args.pro_mode == "hyper_maxcut":
        self.log(f"{split}/solved_cost", middle_size, prog_bar=True, on_epoch=True, sync_dist=True)
      elif self.args.pro_mode in ["normal_hyper_mis", "strong_hyper_mis"]:
        self.log(f"{split}/solved_cost", best_size, prog_bar=True, on_epoch=True, sync_dist=True)
      else:
        print("wrong with test pro_mode!")
      return metrics

  def validation_step(self, batch, batch_idx):
    return self.test_step(batch, batch_idx, split='val')
