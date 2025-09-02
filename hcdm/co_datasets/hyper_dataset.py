"""HYPER dataset."""

import glob
import os
import numpy as np
import torch
from torch_geometric.data import Data as GraphData
import random

class HYPERDataset(torch.utils.data.Dataset):
  def __init__(self, data_file, pro_mode, data_label_dir=None):
    self.data_file = data_file
    self.file_lines = glob.glob(data_file)
    self.data_label_dir = data_label_dir
    self.pro_mode = pro_mode
    print(f'Loaded "{data_file}" with {len(self.file_lines)} examples')

  def __len__(self):
    return len(self.file_lines)

  def get_example(self, idx):
      with open(self.file_lines[idx], "r") as f:
        file = f.read()
      lines = file.split('\n')
      header = {}
      info = lines[0].split(' ')
      header['num_nodes'] = int(info[0])
      header['num_constraints'] = int(info[1])
      constraints = []
      i = 0
      for con in lines[1:-1]:
        temp = con.split(' ')
        constraints.append([int(x) for x in temp])
        i += 1
      num_nodes = header['num_nodes']
      base_name = f.name[f.name.rfind('/')+1:f.name.rfind('.')]

      if self.data_label_dir is None:
        node_labels = [random.randint(0, 1) for _ in range(num_nodes)]
        if node_labels is not None and node_labels[0] is not None:
          node_labels = np.array(node_labels, dtype=np.int64)
        else:
          node_labels = np.zeros(num_nodes, dtype=np.int64)
      else:
        base_label_file = os.path.basename(self.file_lines[idx]).replace('.txt', '_result.txt')
        node_label_file = os.path.join(self.data_label_dir, base_label_file)
        with open(node_label_file, 'r') as f:
          lines = f.readlines()
          start_index = lines.index("Best Solution:\n") + 1
          node_labels = [int(line.split(":")[1].strip()) for line in lines[start_index:] if ":" in line]

        node_labels = np.array(node_labels, dtype=np.int64)
        assert node_labels.shape[0] == num_nodes

      max_len = max(len(sublist) for sublist in constraints)
      hyperedges = np.array([sublist + [0] * (max_len - len(sublist)) for sublist in constraints]) - 1
      hyper_edges = [list(row[:len(sublist)]) for row, sublist in zip(hyperedges, constraints)]

      edges = []
      for hyper_edge in hyper_edges:
          for i in range(len(hyper_edge)):
              for j in range(i + 1, len(hyper_edge)):
                  edges.append([hyper_edge[i], hyper_edge[j]])
      edges = np.array(edges, dtype=np.int64)
      edges = np.concatenate([edges, edges[:, ::-1]], axis=0)
      self_loop = np.arange(num_nodes).reshape(-1, 1).repeat(2, axis=1)
      edges = np.concatenate([edges, self_loop], axis=0)
      edges = edges.T

      num_hyper_edges = len(hyper_edges)
      H = np.zeros((num_nodes, num_hyper_edges), dtype=int)
      for j, edge in enumerate(hyper_edges):
          for i in edge:
              H[i, j] = 1
      G = self.generate_G_from_H(H)

      return num_nodes, node_labels, edges, hyperedges, G, base_name

  def __getitem__(self, idx):
    num_nodes, node_labels, edge_index, hyperedge_index, G, base_name = self.get_example(idx)
    graph_data = GraphData(x=torch.from_numpy(node_labels),
                           edge_index=torch.from_numpy(edge_index),
                           hyperedge_index=torch.from_numpy(hyperedge_index),
                           G=torch.from_numpy(G),
                           base_name=base_name
                           )

    point_indicator = np.array([num_nodes], dtype=np.int64)
    return (
        torch.LongTensor(np.array([idx], dtype=np.int64)),
        graph_data,
        torch.from_numpy(point_indicator).long(),
    )

  def generate_G_from_H(self, H, variable_weight=False):
    if type(H) != list:
        return self._generate_G_from_H(H, variable_weight)
    else:
        G = []
        for sub_H in H:
            G.append(self.generate_G_from_H(sub_H, variable_weight))
        return G

  def _generate_G_from_H(self, H, variable_weight=False):
    H = np.array(H)
    n_edge = H.shape[1]
    W = np.ones(n_edge)

    epsilon = 1e-8
    DV = np.sum(H * W, axis=1) + epsilon
    DE = np.sum(H, axis=0) + epsilon

    invDE = np.mat(np.diag(np.power(DE, -1)))
    DV2 = np.mat(np.diag(np.power(DV, -0.5)))
    W = np.mat(np.diag(W))
    H = np.mat(H)
    HT = H.T

    if variable_weight:
        DV2_H = DV2 * H
        invDE_HT_DV2 = invDE * HT * DV2
        return DV2_H, W, invDE_HT_DV2
    else:
        G = DV2 * H * W * invDE * HT * DV2
        return G



