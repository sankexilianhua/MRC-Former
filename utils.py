"""Scene loading, PCA, stratified splits and classification metrics."""
import os
from operator import truediv

import numpy as np
import scipy.io as sio
import tifffile as tf
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    cohen_kappa_score,
)


def loadData(name):
    data_path = os.environ.get("MRC_DATA_DIR")
    if not data_path:
        data_path = os.path.join(os.path.dirname(os.getcwd()), "Test/datasets/")
        if not os.path.isdir(data_path):
            data_path = "Data"
            if not os.path.isdir(data_path) and os.path.basename(os.getcwd()) == "pytorch":
                data_path = "../../datasets"
    print(data_path)
    if name == "IP":
        data = sio.loadmat(os.path.join(data_path, "Indian_pines_corrected.mat"))
        print(data["__header__"], data["__version__"], data["__globals__"])
        data = data["indian_pines_corrected"]
        labels = sio.loadmat(os.path.join(data_path, "Indian_pines_gt.mat"))["indian_pines_gt"]
        classes = 16
        target_names = [
            "Alfalfa",
            "Corn-notill",
            "Corn-mintill",
            "Corn",
            "Grass-pasture",
            "Grass-trees",
            "Grass-pasture-mowed",
            "Hay-windrowed",
            "Oats",
            "Soybean-notill",
            "Soybean-mintill",
            "Soybean-clean",
            "Wheat",
            "Woods",
            "Buildings-Grass-Trees-Drives",
            "Stone-Steel-Towers",
        ]
        print(data.shape)
    elif name in ("PU", "UP"):
        data = sio.loadmat(os.path.join(data_path, "PaviaU.mat"))["paviaU"]
        labels = sio.loadmat(os.path.join(data_path, "PaviaU_gt.mat"))["paviaU_gt"]
        classes = 9
        target_names = [
            "Asphalt",
            "Meadows",
            "Gravel",
            "Trees",
            "Painted Metal Sheet",
            "Bare Soil",
            "Bitumen",
            "Self-Blocking Bricks",
            "Shadows",
        ]
    elif name == "HO":
        data = tf.imread(os.path.join(data_path, "Houston2013_AHSI.tif"))
        train_labels = tf.imread(os.path.join(data_path, "val_lab2.tif"))
        test_labels = tf.imread(os.path.join(data_path, "train_lab2.tif"))
        all_labels = np.zeros((train_labels.shape[0], train_labels.shape[1]))
        for i in range(train_labels.shape[0]):
            for j in range(train_labels.shape[1]):
                if train_labels[i, j] != 0:
                    all_labels[i, j] = train_labels[i, j]
                if test_labels[i, j] != 0:
                    all_labels[i, j] = test_labels[i, j]
        classes = 15
        target_names = [
            "Healthy grass",
            "Stressed grass",
            "Synthetic grass",
            "Trees",
            "Soil",
            "Water",
            "Residential",
            "Commercial",
            "Road",
            "Highway",
            "Railway",
            "Parking Lot 1",
            "Parking Lot 2",
            "Tennis Court",
            "Running Track",
        ]
        labels = all_labels
    else:
        raise ValueError("Choose IP, PU or HO")
    return data, labels, target_names, classes


def splitTrainTestSet(X, y, testRatio, randomState=344):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=testRatio, random_state=randomState, stratify=y
    )
    return X_train, X_test, y_train, y_test


def applyPCA(X, y, numComponents=75):
    newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
    return newX, pca


def createImageIndex(X, y, removeZeroLabels=True):
    patchesData = np.zeros((X.shape[0] * X.shape[1], 2))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    print(patchesLabels.shape, 1)
    patchIndex = 0
    for r in range(X.shape[0]):
        for c in range(X.shape[1]):
            patchesData[patchIndex, 0] = r
            patchesData[patchIndex, 1] = c
            patchesLabels[patchIndex] = y[r, c]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        print(patchesLabels.shape, 1.5)
        patchesData = patchesData[patchesLabels > 0, :]
        patchesLabels = patchesLabels[patchesLabels > 0]
        patchesLabels -= 1
        print(patchesLabels.shape, 2)
    return patchesData, patchesLabels


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def AA_andEachClassAccuracy(confusion_matrix):
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc


def reports(y_pred, y_test, target_names):
    classification = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    oa = accuracy_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test, y_pred)
    return classification, confusion, 0, 0, oa * 100, each_acc * 100, aa * 100, kappa * 100
