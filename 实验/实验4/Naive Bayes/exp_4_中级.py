import numpy as np

# 1. 加载 semeion.data.txt
def load_semeion(path):
    data = np.loadtxt(path)
    X = data[:, :256]
    y = np.argmax(data[:, 256:], axis=1)
    return X, y

# 2. 分层采样（自实现）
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

# 3. Gaussian Naive Bayes 自实现
class GaussianNB:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mean = {}
        self.var = {}
        self.prior = {}

        for cls in self.classes:
            X_c = X[y == cls]
            self.mean[cls] = np.mean(X_c, axis=0)
            self.var[cls] = np.var(X_c, axis=0) + 1e-6  # 防止除 0
            self.prior[cls] = len(X_c) / len(X)

    def gaussian_pdf(self, cls, x):
        mean = self.mean[cls]
        var = self.var[cls]
        return -0.5 * np.sum(np.log(2 * np.pi * var)) \
               -0.5 * np.sum((x - mean)**2 / var)

    def predict_one(self, x):
        posteriors = []
        for cls in self.classes:
            log_prior = np.log(self.prior[cls])
            log_likelihood = self.gaussian_pdf(cls, x)
            posteriors.append(log_prior + log_likelihood)
        return self.classes[np.argmax(posteriors)]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

# 4. 混淆矩阵 & Precision/Recall/F1 (每类)
def confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def precision_recall_f1(cm):
    num_classes = cm.shape[0]
    precision = np.zeros(num_classes)
    recall = np.zeros(num_classes)
    f1 = np.zeros(num_classes)

    for c in range(num_classes):
        TP = cm[c, c]
        FP = cm[:, c].sum() - TP
        FN = cm[c, :].sum() - TP

        precision[c] = TP / (TP + FP + 1e-12)
        recall[c] = TP / (TP + FN + 1e-12)
        f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c] + 1e-12)

    return precision, recall, f1

# 5. 主流程
if __name__ == "__main__":
    X, y = load_semeion("semeion.data.txt")

    X_train, y_train, X_test, y_test = stratified_split(X, y, 0.7)

    model = GaussianNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    precision, recall, f1 = precision_recall_f1(cm)

    print("Confusion Matrix:\n", cm)
    print("\nPrecision per class:\n", precision)
    print("\nRecall per class:\n", recall)
    print("\nF1-score per class:\n", f1)
