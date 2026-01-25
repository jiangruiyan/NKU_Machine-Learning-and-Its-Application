import csv
import math
from collections import Counter, defaultdict
import random

def load_csv(path):
    """
    读取 csv 文件
    返回：features(list of dict), labels(list), feature_names(list)
    """
    with open(path, 'r', encoding='gbk') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = list(reader)

    feature_names = header[:-1]
    features = []
    labels = []

    for row in data:
        feat = {feature_names[i]: row[i] for i in range(len(feature_names))}
        features.append(feat)
        labels.append(row[-1])

    return features, labels, feature_names

def entropy(labels):
    """
    计算信息熵
    """
    total = len(labels)
    counter = Counter(labels)

    ent = 0.0
    for cnt in counter.values():
        p = cnt / total
        ent -= p * math.log2(p)

    return ent

def information_gain(features, labels, feature_name):
    """
    计算某一离散属性的信息增益
    """
    base_entropy = entropy(labels)

    subsets = defaultdict(list)
    for feat, label in zip(features, labels):
        subsets[feat[feature_name]].append(label)

    cond_entropy = 0.0
    total = len(labels)
    for subset_labels in subsets.values():
        weight = len(subset_labels) / total
        cond_entropy += weight * entropy(subset_labels)

    return base_entropy - cond_entropy

def majority_vote(labels):
    """
    返回出现次数最多的类别
    """
    return Counter(labels).most_common(1)[0][0]


def build_id3_tree(features, labels, feature_names):
    """
    递归构建 ID3 决策树
    返回树结构（dict 或 标签）
    """

    # 情况1：样本全属于同一类
    if len(set(labels)) == 1:
        return labels[0]

    # 情况2：无可用特征
    if not feature_names:
        return majority_vote(labels)

    # 选择信息增益最大的特征
    gains = []
    for fname in feature_names:
        gain = information_gain(features, labels, fname)
        gains.append((gain, fname))

    _, best_feature = max(gains, key=lambda x: x[0])

    tree = {best_feature: {}}

    # 按最佳特征划分子集
    feature_values = set(feat[best_feature] for feat in features)

    for value in feature_values:
        sub_features = []
        sub_labels = []

        for feat, label in zip(features, labels):
            if feat[best_feature] == value:
                new_feat = feat.copy()
                del new_feat[best_feature]
                sub_features.append(new_feat)
                sub_labels.append(label)

        # 递归
        subtree = build_id3_tree(
            sub_features,
            sub_labels,
            [f for f in feature_names if f != best_feature]
        )

        tree[best_feature][value] = subtree

    return tree

def predict(tree, sample):
    """
    使用 ID3 决策树预测单个样本
    """
    if not isinstance(tree, dict):
        return tree

    feature = next(iter(tree))
    value = sample.get(feature)

    if value not in tree[feature]:
        return None  # 理论上测试集不应出现

    return predict(tree[feature][value], sample)

def accuracy(tree, features, labels):
    correct = 0
    for feat, label in zip(features, labels):
        pred = predict(tree, feat)
        if pred == label:
            correct += 1
    return correct / len(labels)

# # -------------------剪枝-------------------
# def predict(tree, sample):
#     if not isinstance(tree, dict):
#         return tree
#     feature = next(iter(tree))
#     value = sample.get(feature)
#     if value not in tree[feature]:
#         return None
#     return predict(tree[feature][value], sample)
#
# def accuracy(tree, X, y):
#     return sum(
#         1 for s, lab in zip(X, y) if predict(tree, s) == lab
#     ) / len(y)
#
# def prune_id3(tree, X_val, y_val, X_train, y_train):
#     if not isinstance(tree, dict):
#         return tree
#
#     feature = next(iter(tree))
#     branches = tree[feature]
#
#     # 递归剪枝子树
#     for v in list(branches.keys()):
#         Xv_tr, yv_tr = [], []
#         Xv_val, yv_val = [], []
#
#         for x, y in zip(X_train, y_train):
#             if x.get(feature) == v:
#                 nx = x.copy()
#                 del nx[feature]
#                 Xv_tr.append(nx)
#                 yv_tr.append(y)
#
#         for x, y in zip(X_val, y_val):
#             if x.get(feature) == v:
#                 nx = x.copy()
#                 del nx[feature]
#                 Xv_val.append(nx)
#                 yv_val.append(y)
#
#         branches[v] = prune_id3(branches[v], Xv_val, yv_val, Xv_tr, yv_tr)
#
#     if not y_val:
#         return tree
#
#     acc_before = accuracy(tree, X_val, y_val)
#     leaf = majority_vote(y_train)
#     acc_after = sum(1 for y in y_val if y == leaf) / len(y_val)
#
#     return leaf if acc_after >= acc_before else tree

if __name__ == "__main__":
    # 修改为你的实际路径
    train_path = "watermelon-train1.csv"
    test_path = "watermelon-test1.csv"

    # 训练集
    train_features, train_labels, feature_names = load_csv(train_path)

    # 构建 ID3 决策树
    tree = build_id3_tree(train_features, train_labels, feature_names)

    # 测试集
    test_features, test_labels, _ = load_csv(test_path)

    # 计算精度
    acc = accuracy(tree, test_features, test_labels)

    print(f"watermelon-test1 分类精度：{acc:.2f}")

    # # -------------------剪枝-------------------
    # X, y, features = load_csv(train_path)
    # Xt, yt, _ = load_csv(test_path)
    #
    # # 划分验证集
    # idx = list(range(len(y)))
    # random.seed(0)
    # random.shuffle(idx)
    # split = int(0.8 * len(idx))
    # tr_idx, val_idx = idx[:split], idx[split:]
    #
    # X_tr = [X[i] for i in tr_idx]
    # y_tr = [y[i] for i in tr_idx]
    # X_val = [X[i] for i in val_idx]
    # y_val = [y[i] for i in val_idx]
    #
    # tree = build_id3_tree(X_tr, y_tr, features)
    # tree_pruned = prune_id3(tree, X_val, y_val, X_tr, y_tr)
    #
    # print(f"ID3 剪枝后精度：{accuracy(tree_pruned, Xt, yt):.2f}")