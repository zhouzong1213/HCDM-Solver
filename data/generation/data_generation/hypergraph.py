from abc import ABC, abstractmethod
import numpy as np
import random
from pathlib import Path
import tqdm

class GraphSampler(ABC):
    @abstractmethod
    def generate_graph(self):
        pass

class RandomHypergraph:
    def __init__(self, min_n, max_n, min_m, max_m, min_d, max_d):
        self.min_n = min_n
        self.max_n = max_n
        self.min_m = min_m
        self.max_m = max_m
        self.min_d = min_d
        self.max_d = max_d

    def __str__(self):
        return f"Hypergraph_{self.min_n}_{self.max_n}_{int(self.min_n * 1.2)}_{int(self.min_n * 1.5)}_{self.min_d}_{self.max_d}"

    def generate_hypergraph(self):
        n = random.randint(self.min_n, self.max_n)
        m = random.randint(self.min_m, self.max_m)

        I = np.zeros((n, m), dtype=int)

        while True:
            for i in range(n):
                degree = random.randint(self.min_d, self.max_d)
                edges = random.sample(range(m), degree)
                I[i, edges] = 1

            edge_degrees = np.sum(I, axis=0)
            I = I[:, edge_degrees > 1]

            node_degrees = np.sum(I, axis=1)
            I = I[node_degrees > 0, :]
            nn, mm = I.shape

            if nn < n:
                additional_nodes = n - nn
                new_nodes = np.zeros((additional_nodes, mm), dtype=int) #
                I = np.vstack((I, new_nodes))
                for i in range(nn, n):
                    degree = random.randint(self.min_d, self.max_d)
                    edges = random.sample(range(mm), degree)
                    I[i, edges] = 1
            nn, mm = I.shape
            print(f"nn: {nn}, mm: {mm}")
            if nn == self.min_n and (self.min_n * 1.2) <= mm <= (self.min_n * 1.5):
                break
            print("Graph does not meet requirements, regenerating...")
            # assert nn == self.min_n and (self.min_n*1.2) <= mm <= (self.min_n*1.5)

        constraints = []
        for i in range(mm):
            nodes = list(np.argwhere(I[:, i] > 0).T[0])
            if len(nodes) > 1:
                constraints.append(nodes)

        return nn, mm, constraints


class HyperGraphGenerator:
    def __init__(self, output_path, graph_sampler, num_graphs=1):
        self.num_graphs = num_graphs
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.graph_sampler = graph_sampler

    def save_hypergraph(self, node_count, edge_count, constraints, filename):
        file_path = self.output_path / f"{filename}.txt"

        with open(file_path, 'w') as f:
            f.write(f"{node_count} {edge_count}\n")
            for constraint in constraints:
                f.write(" ".join(str(node + 1) for node in constraint) + "\n")

    def generate(self, gen_labels=False, weighted=False):
        for i in tqdm.tqdm(range(self.num_graphs)):
            # 获取超图信息
            node_count, edge_count, constraints = self.graph_sampler.generate_hypergraph()
            filename = f"{str(self.graph_sampler)}_{i}"
            self.save_hypergraph(node_count, edge_count, constraints, filename)
