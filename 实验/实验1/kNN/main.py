import numpy as np
from collections import Counter
import random

def euclidean_distance(a, b):
    """计算两个向量的欧氏距离"""
    return np.sqrt(np.sum((a - b) ** 2))

def knn_predict(x_train, y_train, x_test, k):
    """对单个样本进行预测"""
    # 计算所有训练样本到测试样本的距离
    distances = [euclidean_distance(x_test, x_tr) for x_tr in x_train]
    # 找到距离最小的 k 个索引
    nn_idx = np.argsort(distances)[:k]
    # 取出对应标签
    nn_labels = y_train[nn_idx]
    # 投票（多数表决）
    count = Counter(nn_labels)
    most_common = count.most_common()
    # 判断是否有平票
    if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
        # 平票时随机选择一个
        candidates = [lbl for lbl, freq in most_common if freq == most_common[0][1]]
        return random.choice(candidates)
    else:
        return most_common[0][0]

def loo_eval(x, y, k):
    """留一法交叉验证"""
    n = len(x)
    correct = 0
    for i in range(n):
        # 留出第 i 个作为测试，其余作为训练
        x_train = np.delete(x, i, axis=0)
        y_train = np.delete(y, i, axis=0)
        x_test, y_test = x[i], y[i]

        y_pred = knn_predict(x_train, y_train, x_test, k)
        if y_pred == y_test:
            correct += 1

        # 进度提示
        if (i + 1) % 100 == 0:
            print(f"  已完成 {i+1}/{n} 轮")
    return correct / n

# 主流程
raw = np.loadtxt('semeion.data')
x, y = raw[:, :256], np.argmax(raw[:, 256:], axis=1)

for k in [1, 3, 5, 7, 11, 13]:
    acc = loo_eval(x, y, k)
    print(f'k={k}  LOO 准确率 = {acc:.4f}')

