import numpy as np
import random
import copy
import os
import time
import torch
import torch.nn.functional as F

class SASolver():
    def __init__(self, t, N_realize, Niter_h, hyper, pro_mode, K, inc, storage_path, test_sample):
        self.output_folder = os.path.join(storage_path, test_sample)
        self.t = t
        self.N_realize = N_realize
        self.Niter_h = Niter_h
        self.hyper = hyper
        self.mode = pro_mode
        self.K = K
        self.inc = inc
        self.best_global_res = None
        self.best_global_score = float('-inf')
        self.mid_independent_count = 0   # "Current diffusion MIS result are independent"
        self.best_independent_count = 0  # "Current SA MIS result are independent"
        self.valid_mis_count = 0         # "Current greedy MIS result are independent"

    def solve_sa_only(self, predict_labels, filtered_edges, base_file_name):
        self.n = len(predict_labels)
        self.file_name = base_file_name
        self.best_outs = predict_labels
        self.constraints = [[node + 1 for node in edge] for edge in filtered_edges]
        self.info = {x + 1: [] for x in range(self.n)}
        for constraint in self.constraints:
            for node in constraint:
                self.info[abs(node)].append(constraint)
        best_size = self.solve_single_file_sa_only()
        return best_size

    def solve_train(self, predict_labels, filtered_edges, target_solution):
        self.n = len(predict_labels)
        normalized_labels = self.sigmoid_mapping(predict_labels)
        self.best_outs = {i + 1: label for i, label in enumerate(normalized_labels)}
        res = self.best_outs
        if self.mode == "hyper_maxcut":
            lost_ratio, cut_size = self.calculate_cut_train_size(res, target_solution, filtered_edges)
        elif self.mode in ["normal_hyper_mis", "strong_hyper_mis"]:
            lost_ratio, mis_size = self.calculate_mis_train_size(res, target_solution, filtered_edges)
        return lost_ratio

    def solve_mid(self, predict_labels, filtered_edges):
        self.n = len(predict_labels)
        normalized_labels = self.sigmoid_mapping(predict_labels)
        self.best_outs = {i + 1: label for i, label in enumerate(normalized_labels)}
        self.constraints = [[node + 1 for node in edge] for edge in filtered_edges]
        res = self.best_outs
        if self.mode == "hyper_maxcut":
            lost_ratio, cut_size = self.calculate_cut_size(res)
        elif self.mode in ["normal_hyper_mis", "strong_hyper_mis"]:
            lost_ratio, mis_size = self.calculate_mis_size(res)
        return lost_ratio

    def sigmoid_mapping(self,output):
        output = np.clip(output, -500, 500)
        return (1 / (1 + np.exp(-output)) >= 0.5).astype(int)

    def solve_test(self, predict_labels, filtered_edges):
        self.n = len(predict_labels)
        normalized_labels = self.sigmoid_mapping(predict_labels)
        self.best_outs = {i + 1: label for i, label in enumerate(normalized_labels)}
        self.constraints = [[node + 1 for node in edge] for edge in filtered_edges]
        self.info = {x + 1: [] for x in range(self.n)}
        for constraint in self.constraints:
            for node in constraint:
                self.info[abs(node)].append(constraint)
        best_cut_size = self.solve_single_file()
        return best_cut_size

    def solve_test_mid(self, predict_labels, filtered_edges):
        self.n = len(predict_labels)
        normalized_labels = self.sigmoid_mapping(predict_labels)
        self.best_outs = {i + 1: label for i, label in enumerate(normalized_labels)}
        self.constraints = [[node + 1 for node in edge] for edge in filtered_edges]
        res = self.best_outs
        lost, mis_size = self.calculate_mis_size(res)
        print("mid result: ",lost)

        is_valid = self.is_mis_valid(res)
        if is_valid:
            print("Current mid MIS result are independent")
            lost_ratio, mis_size = self.calculate_mis_size(res)
            self.mid_independent_count += 1
        else:
            print("Current mid MIS result are not independent")
            self.info = {x + 1: [] for x in range(self.n)}
            for constraint in self.constraints:
                for node in constraint:
                    self.info[abs(node)].append(constraint)
            best_global_res = None
            best_global_score = float('-inf')
            for _ in range(self.K):
                res = self.centralized_train()
                if self.mode == "normal_hyper_mis":
                    score = self.loss_mis_normal(res, self.constraints, [1 for _ in range(len(self.constraints))], self.inc)
                elif self.mode == "strong_hyper_mis":
                    score = self.loss_mis_strong(res, self.constraints, [1 for _ in range(len(self.constraints))], self.inc)
                if score > best_global_score:
                    best_global_res = copy.deepcopy(res)
                    best_global_score = score
            res = best_global_res
            is_valid = self.is_mis_valid(res)
            if is_valid:
                print("Current best MIS result are independent")
                self.best_independent_count += 1
                lost_ratio, mis_size = self.calculate_mis_size(res)
            else:
                print("Current best MIS result are not independent")
                res = self.greedy_repair(res)
                lost_ratio, mis_size = self.calculate_mis_size(res)
                self.valid_mis_count += 1
                if not self.is_mis_valid(res):
                    print("Current re_build best MIS result are not independent")
        return lost_ratio

    def solve_single_file(self):
        best_global_res = None
        best_global_score = float('-inf')
        for _ in range(self.K):
            res = self.centralized_train()
            if self.mode == "hyper_maxcut":
                score = self.loss_maxcut(res, self.constraints, [1 for _ in range(len(self.constraints))], self.inc)
                if score > best_global_score:
                    best_global_res = copy.deepcopy(res)
                    best_global_score = score
            elif self.mode == "normal_hyper_mis":
                score = self.loss_mis_normal(res, self.constraints, [1 for _ in range(len(self.constraints))], self.inc)
                if score > best_global_score:
                    best_global_res = copy.deepcopy(res)
                    best_global_score = score
            elif self.mode == "strong_hyper_mis":
                score = self.loss_mis_strong(res, self.constraints, [1 for _ in range(len(self.constraints))], self.inc)
                if score > best_global_score:
                    best_global_res = copy.deepcopy(res)
                    best_global_score = score
        if self.mode == "hyper_maxcut":
            nor_size, cut_size = self.calculate_cut_size(best_global_res)
        elif self.mode in ["normal_hyper_mis", "strong_hyper_mis"]:
            nor_size, mis_size = self.calculate_mis_test_size(best_global_res)
        return nor_size


    def solve_single_file_sa_only(self):
        start_time = time.time()
        best_global_res = None
        best_global_score = float('-inf')
        for _ in range(self.K):
            res = self.centralized_train()
            if self.mode == "hyper_maxcut":
                loss = self.loss_maxcut
                calculate_algorithm = self.calculate_cut_size
            elif self.mode == "normal_hyper_mis":
                loss = self.loss_mis_normal
                calculate_algorithm = self.calculate_mis_test_size
            elif self.mode == "strong_hyper_mis":
                loss = self.loss_mis_strong
                calculate_algorithm = self.calculate_mis_test_size
            score = loss(res, self.constraints, [1 for _ in range(len(self.constraints))], self.inc)
            if score > best_global_score:
                best_global_res = copy.deepcopy(res)
                best_global_score = score
        end_time = time.time()
        processing_time = end_time - start_time
        nor_size, size = calculate_algorithm(best_global_res)
        output_file_path = os.path.join(self.output_folder, f"{self.file_name[0]}_result.txt")
        self.save_best_solution(output_file_path, best_global_res, best_global_score, nor_size, size, processing_time)

    def centralized_train(self):
        all_weights = [1.0 for _ in self.constraints]
        weights = self.all_to_weights(all_weights, self.n, self.constraints)
        res, score = self.mapping_distribution(self.best_outs, all_weights, weights)
        return res

    def all_to_weights(self, all_weights, n, C):
        weights = {x + 1: [] for x in range(n)}
        for c, w in zip(C, all_weights):
            for node in c:
                weights[abs(node)].append(w)
        return weights

    def mapping_distribution(self, best_outs, all_weights, weights):
        best_score = float('inf')
        if self.mode == "hyper_maxcut":
            loss = self.loss_maxcut
        elif self.mode == "normal_hyper_mis":
            loss = self.loss_mis_normal
        elif self.mode == "strong_hyper_mis":
            loss = self.loss_mis_strong

        for rea in range(self.N_realize):
            res = best_outs
            best_score = loss(res, self.constraints, weights, self.hyper)
            best_res = copy.deepcopy(res)
            t = self.t
            prev_score = best_score

            for j in range(self.Niter_h):
                if self.n > 1000000:
                    num_nodes_to_sample = max(1, int(0.05 * self.n))
                    ord = random.sample(range(1, self.n + 1), num_nodes_to_sample)
                else:
                    ord = random.sample(range(1, self.n + 1), self.n)
                for i in ord:
                    temp = copy.deepcopy(res)
                    temp[i] = 1 - res[i]
                    lt = loss(temp, self.info[i], weights[i], hyper=self.hyper)
                    l1 = loss(res, self.info[i], weights[i], hyper=self.hyper)
                    if lt < l1 or np.exp(-(lt - l1) / t) > np.random.uniform(0, 1):
                        res = copy.deepcopy(temp)
                t *= 0.95
                if (j + 1) % 100 == 0:
                    if l1 == prev_score:
                        print('early stopping of SA')
                        break
                    else:
                        prev_score = l1

            score = loss(res, self.constraints, weights)
            if score < best_score:
                best_res = copy.deepcopy(res)
                best_score = score
        return best_res, best_score

    def save_best_solution(self, output_file_path, best_res, best_score, nor_cut_size, cut_size, processing_time):
        with open(output_file_path, 'w') as f:
            f.write(f"Node Edges: {self.n, len(self.constraints)}\n")
            # f.write(f"Time: {processing_time}\n")
            f.write(f"Best Cut Size: ({nor_cut_size:.4f}) ({cut_size}/{len(self.constraints)})\n")
            f.write(f"Best Score: {best_score}\n")
            f.write("Best Solution:\n")
            for key, value in best_res.items():
                f.write(f"{key}: {value}\n")
        print(f"Best solution saved to {output_file_path}")

    def calculate_cut_size(self, best_global_res):
        cut_size = 0
        total_edges = len(self.constraints)
        for edge in self.constraints:
            partitions_in_edge = set(best_global_res[node] for node in edge)
            if len(partitions_in_edge) > 1:
                cut_size += 1
        normalized_cut_size = round(cut_size / total_edges, 4) if total_edges > 0 else 0
        if normalized_cut_size > 1:
            print("wrong with the cut_size!!!")
        return normalized_cut_size, cut_size

    def calculate_cut_train_size(self, best_global_res, target_solution, filtered_edges):
        cut_size = 0
        self.constraints = [[node + 1 for node in edge] for edge in filtered_edges]
        total_edges = len(self.constraints)
        for edge in self.constraints:
            partitions_in_edge = set(best_global_res[node] for node in edge)
            if len(partitions_in_edge) > 1:
                cut_size += 1
        normalized_cut_size = round(cut_size / total_edges, 4) if total_edges > 0 else 0
        normalized_cut_size = 1-normalized_cut_size
        if normalized_cut_size > 1:
            print("wrong with the cut_size!!!")
        return normalized_cut_size, cut_size

    def is_mis_valid(self, best_global_res):
        mis_nodes = {node for node, label in best_global_res.items() if label == 1}
        if self.mode == "normal_hyper_mis":
            for edge in self.constraints:
                if set(edge).issubset(mis_nodes):
                    return False
            return True
        elif self.mode == "strong_hyper_mis":
            mis_nodes = {node for node, label in best_global_res.items() if label == 1}
            for edge in self.constraints:
                count = sum(1 for v in edge if v in mis_nodes)
                if count > 1:
                    return False
            return True

    def calculate_mis_size(self, best_global_res):
        total_nodes = len(best_global_res)
        mis_nodes_count = sum(1 for label in best_global_res.values() if label == 1)
        normalized_mis_size = round(mis_nodes_count / total_nodes, 4) if total_nodes > 0 else 0
        if normalized_mis_size > 1:
            print("wrong with the cut_size!!!")
        return normalized_mis_size, total_nodes

    def calculate_mis_test_size(self, best_global_res):
        if not self.is_mis_valid(best_global_res):
            print("current best MIS result not independent")
        total_nodes = len(best_global_res)
        mis_nodes_count = sum(1 for label in best_global_res.values() if label == 1)
        normalized_mis_size = round(mis_nodes_count / total_nodes, 4) if total_nodes > 0 else 0
        if normalized_mis_size > 1:
            print("wrong with the cut_size!!!")
        return normalized_mis_size, total_nodes

    def greedy_repair(self, solution):
        if self.mode == "normal_hyper_mis":
            for edge in self.constraints:
                edge_list = list(edge)
                all_selected = True
                for u in edge_list:
                    if solution.get(u, 0) != 1:
                        all_selected = False
                        break
                if all_selected:
                    drop = random.choice(edge_list)
                    solution[drop] = 0
            return solution
        elif self.mode == "strong_hyper_mis":
            for edge in self.constraints:
                selected_nodes = [u for u in edge if solution.get(u, 0) == 1]
                if len(selected_nodes) > 1:
                    keep = random.choice(selected_nodes)
                    for u in selected_nodes:
                        if u != keep:
                            solution[u] = 0
            return solution

    def calculate_mis_train_size(self, best_global_res, target_solution, filtered_edges):
        total_nodes = len(best_global_res)
        pred_list = [best_global_res[i + 1] for i in range(len(target_solution))]
        pred_tensor = torch.tensor(pred_list, dtype=torch.float32, device=target_solution.device)
        target_tensor = target_solution.float()
        loss2 = F.binary_cross_entropy(pred_tensor, target_tensor)
        return loss2, total_nodes

    def loss_maxcut(self, x, C, weights, penalty=0, hyper=True):
        loss = 0
        for c, w in zip(C, weights):
            temp_1s = 1
            temp_0s = 1
            if hyper:
                for index in c:
                    temp_1s *= (1 - x[index])
                    temp_0s *= (x[index])
            else:
                for index in c[0:2]:
                    temp_1s *= (1 - x[index])
                    temp_0s *= (x[index])
            temp = (temp_1s + temp_0s - 1)
            loss += temp
        return loss

    def loss_mis_normal(self, x, C, weights, penalty=0, hyper=False):
        p = 1000 * len(x)
        loss = - sum(x.values())
        for c, w in zip(C, weights):
            prod = 1
            for v in c:
                prod *= x[v]
            loss += p * w * prod
        return loss

    def loss_mis_strong(self, x, C, weights, penalty=0, hyper=False):
        p = 1000 * len(x)
        loss = - sum(x.values())
        for c, w in zip(C, weights):
            selected = sum(x[v] for v in c)
            if selected > 1:
                loss += p * w * (selected - 1)
        return loss