"""Zero-padded patch extraction from the original DateSet.IndexDS."""
import random

import numpy as np
import torch
from torch.utils.data import Dataset


def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset : X.shape[0] + x_offset, y_offset : X.shape[1] + y_offset, :] = X
    return newX


class IndexDS(Dataset):
    def __init__(self, Xindex, ytrain, X, WindowSize, augment=True):
        self.len = Xindex.shape[0]
        self.margin = int((WindowSize - 1) / 2)
        self.X = torch.FloatTensor(padWithZeros(X, self.margin).transpose(2, 0, 1))
        self.x_data = torch.FloatTensor(Xindex)
        self.y_data = torch.LongTensor(ytrain)
        self.augment = augment

    def __getitem__(self, index):
        r = int(self.x_data[index, 0])
        c = int(self.x_data[index, 1])
        patch = self.X[:, r : r + 2 * self.margin + 1, c : c + 2 * self.margin + 1].clone()
        if self.augment:
            k = random.randint(1, 3)
            patch = torch.rot90(patch, k=k, dims=[1, 2])
        return patch, self.y_data[index]

    def __len__(self):
        return self.len
