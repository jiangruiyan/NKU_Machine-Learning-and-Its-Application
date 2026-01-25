import csv
from collections import Counter

def load_csv(path):
    with open(path, 'r', encoding='gbk') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = list(reader)

    feature_names = header[:-1]
    X, y = [], []

    for row in data:
        sample = {}
        for i, name in enumerate(feature_names):
            try:
                sample[name] = float(row[i])   # 连续
            except ValueError:
                sample[name] = row[i]          # 离散
        X.append(sample)
        y.append(row[-1])

    return X, y, feature_names

def gini(labels):
    total = len(labels)
    counter = Counter(labels)
    g = 1.0
    for cnt in counter.values():
        p = cnt / total
        g -= p * p
    return g

def best_split_continuous(X, y, feature):
    pairs = sorted(zip(X, y), key=lambda x: x[0][feature])
    best_gini = float('inf')
    best_threshold = None

    for i in range(len(pairs) - 1):
        if pairs[i][1] != pairs[i + 1][1]:
            v1 = pairs[i][0][feature]
            v2 = pairs[i + 1][0][feature]
            threshold = (v1 + v2) / 2

            left_y = [label for sample, label in zip(X, y) if sample[feature] <= threshold]
            right_y = [label for sample, label in zip(X, y) if sample[feature] > threshold]

            g = (len(left_y) / len(y)) * gini(left_y) + \
                (len(right_y) / len(y)) * gini(right_y)

            if g < best_gini:
                best_gini = g
                best_threshold = threshold

    return best_gini, best_threshold

def best_split_discrete(X, y, feature):
    values = list(set(sample[feature] for sample in X))
    best_gini = float('inf')
    best_subset = None

    from itertools import combinations
    for r in range(1, len(values)):
        for subset in combinations(values, r):
            subset = set(subset)

            left_y = [label for sample, label in zip(X, y)
                      if sample[feature] in subset]
            right_y = [label for sample, label in zip(X, y)
                       if sample[feature] not in subset]

            g = (len(left_y) / len(y)) * gini(left_y) + \
                (len(right_y) / len(y)) * gini(right_y)

            if g < best_gini:
                best_gini = g
                best_subset = subset

    return best_gini, best_subset

def majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]

def build_cart_tree(X, y, feature_names):
    # 情况1：全同类
    if len(set(y)) == 1:
        return y[0]

    # 情况2：无特征
    if not feature_names:
        return majority_vote(y)

    best_feature = None
    best_split = None
    best_type = None
    best_gini = float('inf')

    for feature in feature_names:
        if isinstance(X[0][feature], float):
            g, threshold = best_split_continuous(X, y, feature)
            if threshold is not None and g < best_gini:
                best_gini = g
                best_feature = feature
                best_split = threshold
                best_type = 'continuous'
        else:
            g, subset = best_split_discrete(X, y, feature)
            if subset is not None and g < best_gini:
                best_gini = g
                best_feature = feature
                best_split = subset
                best_type = 'discrete'

    if best_feature is None:
        return majority_vote(y)

    tree = {}

    # 连续属性（二叉）
    if best_type == 'continuous':
        tree[(best_feature, best_split)] = {}
        left_X, left_y = [], []
        right_X, right_y = [], []

        for sample, label in zip(X, y):
            if sample[best_feature] <= best_split:
                left_X.append(sample)
                left_y.append(label)
            else:
                right_X.append(sample)
                right_y.append(label)

        tree[(best_feature, best_split)]['<='] = build_cart_tree(
            left_X, left_y, feature_names
        )
        tree[(best_feature, best_split)]['>'] = build_cart_tree(
            right_X, right_y, feature_names
        )

    # 离散属性（二分）
    else:
        tree[(best_feature, tuple(best_split))] = {}
        left_X, left_y = [], []
        right_X, right_y = [], []

        for sample, label in zip(X, y):
            if sample[best_feature] in best_split:
                left_X.append(sample)
                left_y.append(label)
            else:
                right_X.append(sample)
                right_y.append(label)

        tree[(best_feature, tuple(best_split))]['in'] = build_cart_tree(
            left_X, left_y, feature_names
        )
        tree[(best_feature, tuple(best_split))]['not in'] = build_cart_tree(
            right_X, right_y, feature_names
        )

    return tree

def predict(tree, sample):
    if not isinstance(tree, dict):
        return tree

    key = next(iter(tree))

    feature, split = key

    # 连续
    if isinstance(split, float):
        if sample[feature] <= split:
            return predict(tree[key]['<='], sample)
        else:
            return predict(tree[key]['>'], sample)

    # 离散
    else:
        if sample[feature] in split:
            return predict(tree[key]['in'], sample)
        else:
            return predict(tree[key]['not in'], sample)

def accuracy(tree, X, y):
    correct = 0
    for sample, label in zip(X, y):
        if predict(tree, sample) == label:
            correct += 1
    return correct / len(y)

# # ------------------剪枝------------------
# def prune_cart(tree, X_val, y_val, X_train, y_train):
#     if not isinstance(tree, dict):
#         return tree
#
#     key = next(iter(tree))
#     feature, split = key
#
#     if isinstance(split, float):
#         left = tree[key]['<=']
#         right = tree[key]['>']
#
#         Xl_tr = [x for x in X_train if x[feature] <= split]
#         yl_tr = [y for x, y in zip(X_train, y_train) if x[feature] <= split]
#         Xr_tr = [x for x in X_train if x[feature] > split]
#         yr_tr = [y for x, y in zip(X_train, y_train) if x[feature] > split]
#
#         Xl_val = [x for x in X_val if x[feature] <= split]
#         yl_val = [y for x, y in zip(X_val, y_val) if x[feature] <= split]
#         Xr_val = [x for x in X_val if x[feature] > split]
#         yr_val = [y for x, y in zip(X_val, y_val) if x[feature] > split]
#
#         tree[key]['<='] = prune_cart(left, Xl_val, yl_val, Xl_tr, yl_tr)
#         tree[key]['>'] = prune_cart(right, Xr_val, yr_val, Xr_tr, yr_tr)
#
#     else:
#         left = tree[key]['in']
#         right = tree[key]['not in']
#         subset = set(split)
#
#         Xl_tr = [x for x in X_train if x[feature] in subset]
#         yl_tr = [y for x, y in zip(X_train, y_train) if x[feature] in subset]
#         Xr_tr = [x for x in X_train if x[feature] not in subset]
#         yr_tr = [y for x, y in zip(X_train, y_train) if x[feature] not in subset]
#
#         Xl_val = [x for x in X_val if x[feature] in subset]
#         yl_val = [y for x, y in zip(X_val, y_val) if x[feature] in subset]
#         Xr_val = [x for x in X_val if x[feature] not in subset]
#         yr_val = [y for x, y in zip(X_val, y_val) if x[feature] not in subset]
#
#         tree[key]['in'] = prune_cart(left, Xl_val, yl_val, Xl_tr, yl_tr)
#         tree[key]['not in'] = prune_cart(right, Xr_val, yr_val, Xr_tr, yr_tr)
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

    tree = build_cart_tree(X_train, y_train, feature_names)
    acc = accuracy(tree, X_test, y_test)

    print(f"watermelon-test2 CART 分类精度：{acc:.2f}")

    # # ------------------剪枝------------------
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
    # split = int(0.8 * len(idx))
    # tr_idx, val_idx = idx[:split], idx[split:]
    #
    # X_tr = [X_train[i] for i in tr_idx]
    # y_tr = [y_train[i] for i in tr_idx]
    # X_val = [X_train[i] for i in val_idx]
    # y_val = [y_train[i] for i in val_idx]
    #
    # # 先训练“未剪枝树”，再剪枝
    # tree_unpruned = build_cart_tree(X_tr, y_tr, feature_names)
    # tree_pruned = prune_cart(tree_unpruned, X_val, y_val, X_tr, y_tr)
    #
    # # 输出剪枝前后精度
    # acc_pr = accuracy(tree_pruned, X_test, y_test)
    #
    # print(f"watermelon-test2 CART 剪枝后精度：{acc_pr:.2f}")