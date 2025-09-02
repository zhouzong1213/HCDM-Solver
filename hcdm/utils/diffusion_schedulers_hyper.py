"""Schedulers for Denoising Diffusion Probabilistic Models"""

import math
import numpy as np
import torch

class Diffusion(object):
  def __init__(self, T):
    self.T = T
    self.alphabar = self.__cos_noise(np.arange(0, T + 1, 1)) / self.__cos_noise(0)
    self.beta = np.clip(1 - (self.alphabar[1:] / self.alphabar[:-1]), None, 0.999)
    self.betabar = np.cumprod(self.beta)
    self.alpha = np.concatenate((np.array([1.0]), 1 - self.beta))
    self.alphabar = np.cumprod(self.alpha)
  def __cos_noise(self, t):
    offset = 0.008
    return np.cos(math.pi * 0.5 * (t / self.T + offset) / (1 + offset)) ** 2

  def sample(self, x0, t):
    noise_dims = (x0.shape[0],) + tuple((1 for _ in x0.shape[1:]))
    atbar = torch.from_numpy(self.alphabar[t]).view(noise_dims).to(x0.device)
    assert len(atbar.shape) == len(x0.shape), 'Shape mismatch'

    epsilon = torch.randn_like(x0)
    xt = torch.sqrt(atbar) * x0 + torch.sqrt(1.0 - atbar) * epsilon

    return xt, epsilon, atbar

  def predict_x0(self, xt, predicted_epsilon, atbar):
    assert len(atbar.shape) == len(xt.shape), 'Shape mismatch'
    x0_pred = (xt - (torch.sqrt(1.0 - atbar) * predicted_epsilon)) / torch.sqrt(atbar)

    return x0_pred

class InferenceSchedule(object):
  def __init__(self, T=1000, inference_T=1000):
    self.T = T
    self.inference_T = inference_T

  def __call__(self, i):
    assert 0 <= i < self.inference_T
    t1 = self.T - int(
        np.sin((float(i) / self.inference_T) * np.pi / 2) * self.T)
    t1 = np.clip(t1, 1, self.T)
    t2 = self.T - int(np.sin((float(i + 1) / self.inference_T) * np.pi / 2) * self.T)
    t2 = np.clip(t2, 0, self.T - 1)
    return t1, t2
