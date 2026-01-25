import numpy as np
import matplotlib.pyplot as plt

# 1. 加载 semeion.data.txt
def load_semeion(path):
    data = np.loadtxt(path)
    X = data[:, :256]
    y = np.argmax(data[:, 256:], axis=1)
    return X, y

# 2. 分层采样
def stratified_split(X, y, train_ratio=0.7):
    X_train, y_train = [], []
    X_test, y_test = [], []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)
        n_train = int(len(idx) * train_ratio)
        train_idx = idx[:n_train]
        test_idx = idx[n_train:]

        X_train.append(X[train_idx])
        y_train.append(y[train_idx])
        X_test.append(X[test_idx])
        y_test.append(y[test_idx])

    return (np.vstack(X_train), np.hstack(y_train),
            np.vstack(X_test), np.hstack(y_test))

# 3. Gaussian Naive Bayes
class GaussianNB:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mean = {}
        self.var = {}
        self.prior = {}

        for cls in self.classes:
            X_c = X[y == cls]
            self.mean[cls] = np.mean(X_c, axis=0)
            self.var[cls] = np.var(X_c, axis=0) + 1e-6
            self.prior[cls] = len(X_c) / len(X)

    def gaussian_pdf(self, cls, x):
        mean = self.mean[cls]
        var = self.var[cls]
        return -0.5 * np.sum(np.log(2 * np.pi * var)) \
               -0.5 * np.sum((x - mean)**2 / var)

    def predict_proba_one(self, x):
        """返回每类 posterior（未归一化），用于 ROC/AUC"""
        scores = []
        for cls in self.classes:
            log_prior = np.log(self.prior[cls])
            log_like  = self.gaussian_pdf(cls, x)
            scores.append(log_prior + log_like)
        scores = np.array(scores)
        # softmax 归一化成概率
        exp_s = np.exp(scores - np.max(scores))
        return exp_s / np.sum(exp_s)

    def predict_one(self, x):
        probs = self.predict_proba_one(x)
        return self.classes[np.argmax(probs)]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

    def predict_proba(self, X):
        return np.array([self.predict_proba_one(x) for x in X])

# 4. 混淆矩阵
def confusion_matrix(y_true, y_pred, n_classes=10):
    M = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M

# 5. Precision / Recall / F1（每类）
def compute_metrics(cm):
    n = cm.shape[0]
    precision = np.zeros(n)
    recall = np.zeros(n)
    f1 = np.zeros(n)

    for i in range(n):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP

        precision[i] = TP / (TP + FP + 1e-9)
        recall[i]    = TP / (TP + FN + 1e-9)
        f1[i]        = 2 * precision[i] * recall[i] / (precision[i] + recall[i] + 1e-9)

    return precision, recall, f1

# 6. 一对多（OvR）ROC 曲线 + AUC
def compute_roc_auc(y_true, y_score, pos_label):
    """
    y_true: shape (N,)
    y_score: 该类的概率估计 (N,)
    pos_label: 当前类别
    """

    # 将 y_true 转为二分类 [0,1]
    y_bin = (y_true == pos_label).astype(int)

    # 按分数从高到低排序
    desc_idx = np.argsort(-y_score)
    y_score = y_score[desc_idx]
    y_bin = y_bin[desc_idx]

    # 计算 TPR / FPR
    P = np.sum(y_bin)
    N = len(y_bin) - P

    TPR_list = [0.0]
    FPR_list = [0.0]

    TP = 0
    FP = 0

    for i in range(len(y_bin)):
        if y_bin[i] == 1:
            TP += 1
        else:
            FP += 1

        TPR_list.append(TP / (P + 1e-9))
        FPR_list.append(FP / (N + 1e-9))

    # AUC = ∫ TPR dFPR，用梯形法数值积分
    FPR_arr = np.array(FPR_list)
    TPR_arr = np.array(TPR_list)
    auc = np.trapz(TPR_arr, FPR_arr)

    return FPR_arr, TPR_arr, auc

# 7. 主流程
if __name__ == "__main__":
    X, y = load_semeion("semeion.data.txt")
    X_train, y_train, X_test, y_test = stratified_split(X, y)

    nb = GaussianNB()
    nb.fit(X_train, y_train)

    y_pred = nb.predict(X_test)
    y_prob = nb.predict_proba(X_test)

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)

    # 每类 precision/recall/f1
    precision, recall, f1 = compute_metrics(cm)
    print("Precision per class:\n", precision)
    print("Recall per class:\n", recall)
    print("F1 per class:\n", f1)

    # 多分类 ROC + AUC
    aucs = []
    for c in range(10):
        FPR, TPR, auc = compute_roc_auc(y_test, y_prob[:, c], pos_label=c)
        aucs.append(auc)
        print(f"Class {c} AUC = {auc:.4f}")

    print("AUC list:", aucs)

    # 绘图
    for c in range(10):
        FPR, TPR, auc = compute_roc_auc(y_test, y_prob[:, c], pos_label=c)
        plt.plot(FPR, TPR, label=f"class {c} (AUC={auc:.2f})")

    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("Multiclass ROC (One-vs-Rest)")
    plt.legend()
    plt.show()