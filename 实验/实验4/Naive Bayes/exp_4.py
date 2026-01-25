import numpy as np

# 1. 加载数据集 semeion.data.txt
def load_semeion(path):
    """
    semeion.data.txt 每行 256 像素 + 10 位 one-hot 标签
    """
    data = np.loadtxt(path)
    X = data[:, :256]         # 256 维像素
    y = np.argmax(data[:, 256:], axis=1)  # one-hot → 数字 0~9
    return X, y

# 2. 分层采样 7:3（自实现）
def stratified_split(X, y, train_ratio=0.7):
    """
    按类别比例分层采样
    """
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

# 3. Gaussian Naive Bayes 实现
class GaussianNB:
    def fit(self, X, y):
        """
        训练阶段：计算每个类别的先验概率、均值、方差
        """
        self.classes = np.unique(y)
        self.mean = {}
        self.var = {}
        self.prior = {}

        for cls in self.classes:
            X_c = X[y == cls]
            self.mean[cls] = np.mean(X_c, axis=0)
            self.var[cls] = np.var(X_c, axis=0) + 1e-6  # 防止除零
            self.prior[cls] = len(X_c) / len(X)

    def gaussian_pdf(self, x, mean, var):
        """
        计算高斯概率密度（对每一维特征）
        返回 log(P) 更安全，不会数值下溢
        """
        eps = 1e-9
        return -0.5 * np.sum(
            np.log(2 * np.pi * var) + ((x - mean) ** 2) / (var + eps)
        )

    def predict_one(self, x):
        """
        对单个样本预测后验概率最大类别
        """
        posteriors = []

        for cls in self.classes:
            log_prior = np.log(self.prior[cls])
            log_likelihood = self.gaussian_pdf(x, self.mean[cls], self.var[cls])
            posteriors.append(log_prior + log_likelihood)

        return self.classes[np.argmax(posteriors)]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

# 4. 主流程
if __name__ == "__main__":
    # 读取数据
    X, y = load_semeion("semeion.data.txt")

    # 分层采样
    X_train, y_train, X_test, y_test = stratified_split(X, y, train_ratio=0.7)

    # 训练朴素贝叶斯
    model = GaussianNB()
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)

    # 计算准确率
    acc = np.mean(y_pred == y_test)
    print(f"测试集准确率: {acc:.4f}")
