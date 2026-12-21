"""MRC-Former training and evaluation from Train_SPA_main_ryson.py."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spectral
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import FusionVITx
from DateSet import IndexDS
from utils import (
    AverageMeter,
    applyPCA,
    createImageIndex,
    loadData,
    reports,
    splitTrainTestSet,
)


def main():
    parser = argparse.ArgumentParser()
    # 默认直接运行 python train.py，使用下方数据集循环中的训练配置。
    # 传入 --isConfige True 时，下面四项会一起覆盖原配置，未指定的项使用各自的 default。
    # 原脚本用 bool 解析字符串，传入 False 也会开启覆盖。如需默认配置，省略该开关。
    parser.add_argument("--isConfige", type=bool, default=False, help="Enable the overrides below")
    parser.add_argument("--test_ratio", type=float, default=0.9)  # isConfige 开启时的测试集比例
    parser.add_argument("--run_mun", type=int, default=5)  # isConfige 开启时的独立训练次数
    parser.add_argument("--epoches", type=int, default=80)  # isConfige 开启时的训练轮数
    parser.add_argument("--batch_size", type=int, default=128)  # isConfige 开启时的批大小

    args = parser.parse_args()

    device = torch.device("cuda:1")  # 使用当前进程可见的第 2 张 GPU
    if torch.cuda.device_count() < 2:
        raise RuntimeError("cuda:1 is unavailable. Check which GPUs are visible to PyTorch.")
    torch.cuda.set_device(device)
    data_path = Path(".")  # 输出根目录为启动命令所在目录，输入数据路径由 loadData 处理
    (data_path / "weight").mkdir(exist_ok=True)
    (data_path / "img").mkdir(exist_ok=True)

    # ex_text 只决定 Excel 文件名后缀，沿用原实验命名。
    ex_text = "transfomer_super_ryson_hypyramamba_train_num"

    mlp, head = 64, 2  # mlp 传给模型的特征维度 dim，head 为注意力头数
    # 顺序为 is_trans、is_pos、is_cnn。当前模型保留 is_trans 标记，但前向计算不按它分支。
    # is_pos=2 使用对称位置编码，is_cnn=1 在当前模型配置下使用中心保留池化。
    momodel = [1, 2, 1]
    train_num_temp = [0.9, 0.99, 0.95]  # 依次为 IP、PU（UP）、HO 的测试集比例
    model_name = "FusionVITx"  # 用于权重、分类图和结果表的命名，模型由下方 FusionVITx 构建
    datasets = ["IP"]  # 按列表顺序训练，可选 IP、PU、HO
    for dataset in datasets:
        is_trans, is_pos, is_cnn = momodel
        print(momodel)
        print("///////////////////////", momodel, "/////////////////////////")
        if dataset == "PU" or dataset == "UP":
            test_ratio = train_num_temp[1]
        elif dataset == "IP":
            test_ratio = train_num_temp[0]
        elif dataset == "HO":
            test_ratio = train_num_temp[2]
        else:
            test_ratio = 0.98

        # windowSize 为以目标像素为中心的正方形图像块边长，单位为像素。
        if dataset == "HO":
            windowSize = 9
        else:
            windowSize = 11
        # K 为 PCA 保留的主成分数，也是模型输入的光谱通道数。
        if dataset == "IP":
            K = 30
        else:
            K = 20
        print(test_ratio)
        split_number = 0  # 原文件名中的划分标记，实际按 test_ratio 分层抽样
        isTest = True  # 控制训练期间的定期测试，不影响训练结束后的两次评估
        run_mun = 1  # 默认从头训练 1 次，每次重新划分数据并初始化模型和优化器
        epoches = 120  # 每次训练 120 轮，epoch 从 0 开始计数
        epoch_yuzhi = 100  # 第一份权重的候选范围为 epoch 0 到 100，含两端
        batch_size = 128  # 训练、测试和全图预测共用的批大小
        if windowSize >= 17:
            batch_size = 64  # 图像块边长达到 17 时减小批大小
        if args.isConfige:
            test_ratio = args.test_ratio
            run_mun = args.run_mun
            epoches = args.epoches
            batch_size = args.batch_size

        X, y, target_names, classes = loadData(dataset)
        print("Dataset:", dataset)
        print("Unique labels:", np.unique(y))
        print("Label 0 count:", np.sum(y == 0))
        print("Label 255 count:", np.sum(y == 255))

        n, m = y.shape[0], y.shape[1]
        print("数据集获取完成")
        print(X.shape, y.shape)

        sava_name = (
            f"a_{dataset}_{test_ratio}_{split_number}_{model_name}"
            f"_patchSize:{windowSize}_PCA:{K}model:{mlp}{head}"
        )
        print(sava_name)

        # 保留原始场景和标签供全图索引使用。每个数据集只拟合一次 PCA，各次训练共用结果。
        X2 = X
        y_ = y
        if K != X.shape[2]:
            if K == 0:
                K = X.shape[2]
            X, _ = applyPCA(X, y, K)
        else:
            X = (X - np.min(X)) / (np.max(X) - np.min(X))

        weight_name = sava_name.replace(":", "_") if os.name == "nt" else sava_name
        # 两份权重分别记录阈值内和全程的最低平均训练损失。多次训练时会复用文件名。
        early_path = data_path / "weight" / f"{weight_name}_min_120_best.pth"
        best_path = data_path / "weight" / f"{weight_name}_min_best.pth"

        all_AA = np.zeros(run_mun * 2)
        all_OA = np.zeros(run_mun * 2)
        all_Kappa = np.zeros(run_mun * 2)
        classes_oa = np.zeros((classes, run_mun * 2))
        for xxx in range(run_mun):

            random_seed = 42 + xxx  # 仅用于分层划分，不固定模型初始化或 PCA 的随机状态
            print("随机种子", random_seed)
            print("数据的形状：", xxx, "   ", X.shape)
            # 默认排除背景并将类别编号从 0 开始排列。全图预测保留背景及原始标签编号。
            X_index, y = createImageIndex(X, y_)
            X_index2, y2 = createImageIndex(X2, y_, removeZeroLabels=False)
            print("分割patch块完成")
            Xtrain, Xtest, ytrain, ytest = splitTrainTestSet(X_index, y, test_ratio, random_seed)
            print("数据的形状：", X.shape)
            print("扩充输入维度")
            trainset = IndexDS(Xtrain, ytrain, X, windowSize)
            testset = IndexDS(Xtest, ytest, X, windowSize)
            allset = IndexDS(X_index2, y2, X, windowSize)
            # 仅打乱训练集顺序。num_workers=0 表示在主进程加载数据。
            train_loader = DataLoader(
                dataset=trainset, batch_size=batch_size, shuffle=True, num_workers=0
            )
            test_loader = DataLoader(
                dataset=testset, batch_size=batch_size, shuffle=False, num_workers=0
            )
            print("数据集加载完成")
            min_loss = 9999  # 跟踪本次训练最低的样本加权平均损失
            min_loss_epoch = 0  # 最近一次达到最低损失的 epoch 编号
            model = FusionVITx(
                classes=classes,  # 输出类别数，来自 loadData
                num_channels=K,
                patch_size=windowSize,
                is_pos=is_pos,
                is_trans=is_trans,
                is_cnn=is_cnn,
                head=head,
                dim=mlp,
            ).to(device)
            # Adam 的 lr 为学习率，weight_decay 为权重衰减系数。
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-06)
            criterion = nn.CrossEntropyLoss().to(device)
            start = time.time()
            for epoch in range(epoches):
                model.train()
                epoch_losses = AverageMeter()

                with tqdm(total=(len(trainset))) as t:
                    t.set_description("epoch:{}/{}".format(epoch, epoches))
                    for data in train_loader:
                        inputs, labels = data
                        inputs = inputs.to(device)
                        labels = labels.to(device)
                        optimizer.zero_grad()

                        outputs = model(inputs)

                        loss = criterion(outputs, labels)
                        loss.backward()
                        optimizer.step()
                        epoch_losses.update(loss.item(), len(inputs))
                        t.set_postfix(loss="{:.6f}".format(epoch_losses.avg))
                        t.update(len(inputs))
                if min_loss >= epoch_losses.avg:
                    min_loss = epoch_losses.avg
                    min_loss_epoch = epoch
                    if epoch <= epoch_yuzhi:
                        torch.save(model.state_dict(), early_path)
                    torch.save(model.state_dict(), best_path)

                model.eval()
                pred = torch.tensor([]).to(device)
                lab = torch.tensor([]).to(device)
                # 在 epoch 10、20、30、40、50 测试，之后每隔 5 轮测试一次。
                if isTest and epoch != 0 and ((epoch % 10 == 0) or (epoch % 5 == 0 and epoch > 50)):
                    with tqdm(total=(len(testset))) as stn:
                        stn.set_description("testing...:")
                        for data in test_loader:
                            inputs, labels = data
                            inputs = inputs.to(device)
                            labels = labels.to(device)
                            with torch.no_grad():
                                preds = model(inputs)

                            softmax = torch.exp(preds)
                            predictions = torch.argmax(softmax, axis=1)
                            pred = torch.cat((pred, predictions), 0)
                            lab = torch.cat((lab, labels), 0)
                            stn.update(len(inputs))

                    pred = np.array(pred.cpu())
                    lab = np.array(lab.cpu())
                    print(sum(pred == lab) / len(pred))
            end = time.time()
            print(start - end)

            model.load_state_dict(torch.load(early_path, map_location=device))
            model.eval()
            pred = torch.tensor([]).to(device)
            lab = torch.tensor([]).to(device)
            start = time.time()
            with tqdm(total=(len(testset))) as cn:
                cn.set_description("testing...:")
                for data in test_loader:
                    inputs, labels = data
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    with torch.no_grad():
                        preds = model(inputs)

                    softmax = torch.exp(preds)
                    predictions = torch.argmax(softmax, axis=1)
                    pred = torch.cat((pred, predictions), 0)
                    lab = torch.cat((lab, labels), 0)
                    cn.update(len(inputs))
            end = time.time()
            pred = np.array(pred.cpu())
            lab = np.array(lab.cpu())
            best_test_min_loss_AA = sum(pred == lab) / len(pred)
            print(best_test_min_loss_AA)
            print(classification_report(lab, pred, digits=4))
            print("运行时间", end - start)
            classification, confusion, _, _, oa, _, aa, kappa = reports(pred, lab, target_names)
            print("结束训练,第", xxx + 1, "轮训练")
            print("最佳min_epoch", min_loss_epoch, "min_loss_AA", best_test_min_loss_AA)
            print(classification)
            for i in range(classes):
                classes_oa[i, xxx] = confusion[i][i] / sum(confusion[i, :])
            print(classes_oa)
            print(confusion)
            print(aa, oa, kappa)
            all_AA[xxx] = aa
            all_OA[xxx] = oa
            all_Kappa[xxx] = kappa

            model.load_state_dict(torch.load(best_path, map_location=device))
            model.eval()
            pred = torch.tensor([]).to(device)
            lab = torch.tensor([]).to(device)
            start = time.time()
            with tqdm(total=(len(testset))) as cn:
                cn.set_description("testing...:")
                for data in test_loader:
                    inputs, labels = data
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    with torch.no_grad():
                        preds = model(inputs)

                    softmax = torch.exp(preds)
                    predictions = torch.argmax(softmax, axis=1)
                    pred = torch.cat((pred, predictions), 0)
                    lab = torch.cat((lab, labels), 0)
                    cn.update(len(inputs))
            end = time.time()
            pred = np.array(pred.cpu())
            lab = np.array(lab.cpu())
            print(classification_report(lab, pred, digits=4))
            classification, confusion, _, _, oa, _, aa, kappa = reports(pred, lab, target_names)
            for i in range(classes):
                classes_oa[i, xxx + run_mun] = confusion[i][i] / sum(confusion[i, :])
            # 沿用原日志标题。这里评估的是全程最低损失权重，实际轮数由 epoches 决定。
            print("150轮的结果")
            print(classes_oa)
            print(confusion)
            print(aa, oa, kappa)
            all_AA[xxx + run_mun] = aa
            all_OA[xxx + run_mun] = oa
            all_Kappa[xxx + run_mun] = kappa

        # 每次训练贡献两份评估结果。Excel 的均值和标准差按全部评估结果计算。
        tatol = run_mun * 2
        result = {}
        print(classes_oa.shape)
        print(classes_oa)
        num_params = sum(p.numel() for p in model.parameters())

        avg_oa = np.sum(all_OA) / tatol
        avg_aa = round(np.sum(all_AA) / tatol, 2)
        avg_kappa = round(np.sum(all_Kappa) / tatol, 2)
        result["模型/数据集"] = sava_name + "_"
        result["参数量"] = num_params
        result["测试运行速度"] = end - start
        result["各个类别"] = " "
        for i in range(classes):
            avg_all = np.sum(classes_oa[i, :]) / tatol
            result[target_names[i] + " all_avg"] = round(avg_all * 100, 2)
        result["平均精度"] = " "
        result["avg_oa"] = round(avg_oa, 2)
        result["avg_aa"] = round(avg_aa, 2)
        result["avg_kappa"] = round(avg_kappa, 2)
        result["每一轮的精度"] = " "
        for i in range(tatol):
            result["oa" + str(i)] = round(all_OA[i], 2)
        result["+-表示，所有类别"] = " "
        for i in range(classes):
            avg_all = np.sum(classes_oa[i, :]) / tatol
            std_oa = np.std(classes_oa[i, :] * 100)
            result[target_names[i] + " mm_avg"] = (
                "{:.2f}".format(round(avg_all * 100, 2)) + "+-" + "{:.2f}".format(round(std_oa, 2))
            )
        result["+-表示，总体精度"] = " "
        result["std_oa"] = round(np.std(all_OA), 2)
        result["std_aa"] = round(np.std(all_AA), 2)
        result["std_kappa"] = round(np.std(all_Kappa), 2)

        result["mm_oa_avg"] = (
            "{:.2f}".format(round(avg_oa, 2)) + "+-" + "{:.2f}".format(round(np.std(all_OA), 2))
        )

        result["mm_aa_avg"] = (
            "{:.2f}".format(round(avg_aa, 2)) + "+-" + "{:.2f}".format(round(np.std(all_AA), 2))
        )

        result["mm_kappa_avg"] = (
            "{:.2f}".format(round(avg_kappa, 2))
            + "+-"
            + "{:.2f}".format(round(np.std(all_Kappa), 2))
        )

        file_path = data_path / f"{dataset}_other_{ex_text}_data.xlsx"
        if not os.path.isfile(file_path):
            df = pd.DataFrame()
            df.to_excel(file_path, index=False)
        else:
            df = pd.read_excel(file_path)
        Data = pd.DataFrame(df, columns=df.columns)
        print(Data)
        new_df = pd.DataFrame(result, index=["1"])
        Data = pd.concat([Data, new_df])
        Data.to_excel(file_path, index=False)

        print("测试生成图片中·-(='—'=)`")

        model = FusionVITx(classes=classes, num_channels=K, patch_size=windowSize).to(device)

        # 使用最后一次训练的全程最低损失权重，按像素原顺序生成分类图。
        all_loader = DataLoader(dataset=allset, batch_size=batch_size, shuffle=False, num_workers=0)

        model.load_state_dict(torch.load(best_path, map_location=device))
        model.eval()
        pred = torch.tensor([]).to(device)
        lab = torch.tensor([]).to(device)
        with tqdm(total=(len(allset))) as t:
            for data in all_loader:
                inputs, labels = data
                inputs = inputs.to(device)
                labels = labels.to(device)
                with torch.no_grad():
                    preds = model(inputs)
                softmax = torch.exp(preds)
                predictions = torch.argmax(softmax, axis=1)
                pred = torch.cat((pred, predictions), 0)
                lab = torch.cat((lab, labels), 0)
                t.update(len(inputs))

        pred = np.array(pred.cpu()).astype(int)
        lab = np.array(lab.cpu()).astype(int)
        black = np.array([0, 0, 0])
        white = np.array([255, 255, 255])

        print(pred.shape, n * m)
        cmap = spectral.spy_colors
        pred2 = np.empty((n * m, 3))
        lab2 = np.empty((n * m, 3))
        print(pred2.shape)
        print(pred.shape)
        pred3 = np.empty((n * m, 3))
        for i in range(m * n):
            pred3[i, :] = white
            pred2[i, :] = cmap[pred[i] + 1, :]
            if lab[i] == 0:
                pred2[i, :] = cmap[0, :]
            else:
                if pred[i] + 1 != lab[i]:
                    pred3[i, :] = black
            lab2[i, :] = cmap[lab[i], :]
        print(pred2.shape)
        pred2 = pred2.reshape((n, m, 3))
        lab2 = lab2.reshape((n, m, 3))
        pred3 = pred3.reshape((n, m, 3))

        img_name1 = os.path.join(data_path, "img/rysonsuijizengiang_new_" + dataset + "_lab.png")
        img_name3 = os.path.join(
            data_path, "img/rysonsuijizengqiang_new3_" + dataset + model_name + "_color.png"
        )
        img_name2 = os.path.join(
            data_path,
            "img/rysonsuijizengqiang_new2_"
            + dataset
            + "_"
            + model_name
            + "_"
            + str(test_ratio)
            + "_pre.png",
        )

        plt.title("Indian Pines Pseudocolor Image")
        plt.axis("off")
        plt.show()
        spectral.save_rgb(img_name1, lab2)
        spectral.save_rgb(img_name3, pred3)
        spectral.save_rgb(img_name2, pred2)


if __name__ == "__main__":
    main()
