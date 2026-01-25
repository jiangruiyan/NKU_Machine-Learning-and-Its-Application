import csv
import math
from collections import Counter, defaultdict

def load_csv(path):
    with open(path, 'r', encoding='gbk') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = list(reader)

    feature_names = header[:-1]
    X = []
    y = []

    for row in data:
        sample = {}
        for i, name in enumerate(feature_names):
            try:
                sample[name] = float(row[i])  # 连续属性
            except ValueError:
                sample[name] = row[i]         # 离散属性
        X.append(sample)
        y.append(row[-1])

    return X, y, feature_names

def entropy(labels):
    total = len(labels)
    counter = Counter(labels)
    ent = 0.0
    for cnt in counter.values():
        p = cnt / total
        ent -= p * math.log2(p)
    return ent

def gain_ratio(parent_labels, subsets):
    total = len(parent_labels)
    base_entropy = entropy(parent_labels)

    cond_entropy = 0.0
    split_info = 0.0

    for subset in subsets:
        if not subset:
            continue
        p = len(subset) / total
        cond_entropy += p * entropy(subset)
        split_info -= p * math.log2(p)

    if split_info == 0:
        return 0

    info_gain = base_entropy - cond_entropy
    return info_gain / split_info

def best_split_continuous(X, y, feature):
    pairs = sorted(zip(X, y), key=lambda x: x[0][feature])
    candidates = []

    for i in range(len(pairs) - 1):
        if pairs[i][1] != pairs[i + 1][1]:
            v1 = pairs[i][0][feature]
            v2 = pairs[i + 1][0][feature]
            candidates.append((v1 + v2) / 2)

    best_gain = -1
    best_threshold = None

    for threshold in candidates:
        left = [label for sample, label in zip(X, y) if sample[feature] <= threshold]
        right = [label for sample, label in zip(X, y) if sample[feature] > threshold]
        gr = gain_ratio(y, [left, right])
        if gr > best_gain:
            best_gain = gr
            best_threshold = threshold

    return best_gain, best_threshold

def majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]

def build_tree(X, y, feature_names):
    # 全同类
    if len(set(y)) == 1:
        return y[0]

    # 无特征
    if not feature_names:
        return majority_vote(y)

    best_feature = None
    best_threshold = None
    best_gain = -1
    best_type = None  # 'discrete' or 'continuous'

    for feature in feature_names:
        # 连续属性
        if isinstance(X[0][feature], float):
            gain, threshold = best_split_continuous(X, y, feature)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold
                best_type = 'continuous'
        else:
            subsets = defaultdict(list)
            for sample, label in zip(X, y):
                subsets[sample[feature]].append(label)
            gr = gain_ratio(y, subsets.values())
            if gr > best_gain:
                best_gain = gr
                best_feature = feature
                best_type = 'discrete'

    if best_feature is None:
        return majority_vote(y)

    tree = {}

    # 连续属性（二叉）
    if best_type == 'continuous':
        tree[(best_feature, best_threshold)] = {}
        left_X, left_y = [], []
        right_X, right_y = [], []

        for sample, label in zip(X, y):
            if sample[best_feature] <= best_threshold:
                left_X.append(sample)
                left_y.append(label)
            else:
                right_X.append(sample)
                right_y.append(label)

        tree[(best_feature, best_threshold)]['<='] = build_tree(
            left_X, left_y, feature_names
        )
        tree[(best_feature, best_threshold)]['>'] = build_tree(
            right_X, right_y, feature_names
        )

    # 离散属性
    else:
        tree[best_feature] = {}
        values = set(sample[best_feature] for sample in X)

        for v in values:
            sub_X, sub_y = [], []
            for sample, label in zip(X, y):
                if sample[best_feature] == v:
                    new_sample = sample.copy()
                    del new_sample[best_feature]
                    sub_X.append(new_sample)
                    sub_y.append(label)

            tree[best_feature][v] = build_tree(
                sub_X, sub_y, [f for f in feature_names if f != best_feature]
            )

    return tree

def predict(tree, sample):
    if not isinstance(tree, dict):
        return tree

    key = next(iter(tree))

    # 连续属性节点
    if isinstance(key, tuple):
        feature, threshold = key
        if sample[feature] <= threshold:
            return predict(tree[key]['<='], sample)
        else:
            return predict(tree[key]['>'], sample)

    # 离散属性节点
    else:
        value = sample.get(key)
        if value not in tree[key]:
            return None
        return predict(tree[key][value], sample)

def accuracy(tree, X, y):
    correct = 0
    for sample, label in zip(X, y):
        if predict(tree, sample) == label:
            correct += 1
    return correct / len(y)

# # -------------------剪枝-------------------
# def prune_c45(tree, X_val, y_val, X_train, y_train):
#     if not isinstance(tree, dict):
#         return tree
#
#     key = next(iter(tree))
#
#     # 连续属性
#     if isinstance(key, tuple):
#         feature, threshold = key
#         left, right = tree[key]['<='], tree[key]['>']
#
#         Xl_tr = [x for x in X_train if x[feature] <= threshold]
#         yl_tr = [y for x, y in zip(X_train, y_train) if x[feature] <= threshold]
#         Xr_tr = [x for x in X_train if x[feature] > threshold]
#         yr_tr = [y for x, y in zip(X_train, y_train) if x[feature] > threshold]
#
#         Xl_val = [x for x in X_val if x[feature] <= threshold]
#         yl_val = [y for x, y in zip(X_val, y_val) if x[feature] <= threshold]
#         Xr_val = [x for x in X_val if x[feature] > threshold]
#         yr_val = [y for x, y in zip(X_val, y_val) if x[feature] > threshold]
#
#         tree[key]['<='] = prune_c45(left, Xl_val, yl_val, Xl_tr, yl_tr)
#         tree[key]['>'] = prune_c45(right, Xr_val, yr_val, Xr_tr, yr_tr)
#
#     # 离散属性
#     else:
#         feature = key
#         for v in list(tree[feature].keys()):
#             Xv_tr = [x for x in X_train if x[feature] == v]
#             yv_tr = [y for x, y in zip(X_train, y_train) if x[feature] == v]
#             Xv_val = [x for x in X_val if x[feature] == v]
#             yv_val = [y for x, y in zip(X_val, y_val) if x[feature] == v]
#             tree[feature][v] = prune_c45(
#                 tree[feature][v], Xv_val, yv_val, Xv_tr, yv_tr
#             )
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
    train_path = "watermelon-train2.csv"
    test_path = "watermelon-test2.csv"

    X_train, y_train, feature_names = load_csv(train_path)
    X_test, y_test, _ = load_csv(test_path)

    tree = build_tree(X_train, y_train, feature_names)
    acc = accuracy(tree, X_test, y_test)

    print(f"watermelon-test2 分类精度：{acc:.2f}")

    # # -------------------剪枝-------------------
    # import random
    #
    # train_path = "watermelon-train2.csv"
    # test_path = "watermelon-test2.csv"
    #
    # X_train, y_train, feature_names = load_csv(train_path)
    # X_test, y_test, _ = load_csv(test_path)
    #
    # # 去掉“编号”特征（非常关键）
    # if "编号" in feature_names:
    #     feature_names = [f for f in feature_names if f != "编号"]
    #     for x in X_train:
    #         x.pop("编号", None)
    #     for x in X_test:
    #         x.pop("编号", None)
    #
    # # 划分验证集（用于剪枝）
    # idx = list(range(len(y_train)))
    # random.seed(0)
    # random.shuffle(idx)
    # split = int(0.8 * len(idx))  # 80% 子训练 + 20% 验证
    # tr_idx, val_idx = idx[:split], idx[split:]
    #
    # X_tr = [X_train[i] for i in tr_idx]
    # y_tr = [y_train[i] for i in tr_idx]
    # X_val = [X_train[i] for i in val_idx]
    # y_val = [y_train[i] for i in val_idx]
    #
    # # 先训练“未剪枝树”，再剪枝
    # tree_unpruned = build_tree(X_tr, y_tr, feature_names)
    # tree_pruned = prune_c45(tree_unpruned, X_val, y_val, X_tr, y_tr)
    #
    # # 输出剪枝前后精度
    # acc_pr = accuracy(tree_pruned, X_test, y_test)
    #
    # print(f"watermelon-test2 C4.5 剪枝后精度：{acc_pr:.2f}")

