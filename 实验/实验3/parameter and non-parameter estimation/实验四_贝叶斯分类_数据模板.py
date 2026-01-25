"""
实验四：贝叶斯分类器

实验目标：
在数据集上应用贝叶斯规则进行分类，计算分类错误率，分析实验结果

数据已生成，请自行实现贝叶斯分类算法
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import os

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
os.makedirs('out', exist_ok=True)

# ============================================================
# 数据生成
# ============================================================

print('='*60)
print('实验四：贝叶斯分类器')
print('='*60)

# 生成数据集1：高分离度
print('\n生成数据集1 (高分离度)...')
X1, y1 = make_classification(
    n_samples=500,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_classes=2,
    n_clusters_per_class=1,
    class_sep=2.0,
    random_state=42
)

# 生成数据集2：低分离度  
print('生成数据集2 (低分离度)...')
X2, y2 = make_classification(
    n_samples=500,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_classes=2,
    n_clusters_per_class=1,
    class_sep=0.5,
    random_state=42
)

# 划分训练集和测试集
X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.3, random_state=42)
X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.3, random_state=42)

print(f'\n数据集1: 训练集{X1_train.shape[0]}样本, 测试集{X1_test.shape[0]}样本')
print(f'数据集2: 训练集{X2_train.shape[0]}样本, 测试集{X2_test.shape[0]}样本')

# ============================================================
# TODO: 请在此处实现贝叶斯分类器
# 贝叶斯分类器实现（高斯贝叶斯）
def fit_gaussian_bayes(X_train, y_train):
    """估计每个类别的均值、协方差和先验概率"""
    classes = np.unique(y_train)
    params = {}
    for c in classes:
        X_c = X_train[y_train == c]
        mean = X_c.mean(axis=0)
        cov = np.cov(X_c, rowvar=False)
        prior = X_c.shape[0] / X_train.shape[0]
        params[c] = {'mean': mean, 'cov': cov, 'prior': prior}
    return params

def predict_gaussian_bayes(X, params):
    """使用高斯贝叶斯进行预测"""
    y_pred = []
    for x in X:
        posteriors = []
        for c, p in params.items():
            mean = p['mean']
            cov = p['cov']
            prior = p['prior']
            # 二维高斯概率密度
            size = len(x)
            det = np.linalg.det(cov)
            inv = np.linalg.inv(cov)
            diff = x - mean
            exponent = -0.5 * diff.T @ inv @ diff
            likelihood = (1.0 / (2*np.pi)**(size/2) / np.sqrt(det)) * np.exp(exponent)
            posterior = likelihood * prior
            posteriors.append(posterior)
        y_pred.append(np.argmax(posteriors))
    return np.array(y_pred)

def plot_decision_boundary(X, y, params, ax, title):
    """绘制决策边界"""
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = predict_gaussian_bayes(grid, params).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, levels=np.arange(-0.5, len(params)+0.5, 1), colors=['red','blue'])
    ax.scatter(X[y==0, 0], X[y==0, 1], c='red', label='类别0', edgecolors='k', alpha=0.6)
    ax.scatter(X[y==1, 0], X[y==1, 1], c='blue', label='类别1', edgecolors='k', alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel('特征1')
    ax.set_ylabel('特征2')
    ax.legend()
    ax.grid(True, alpha=0.3)

# 训练贝叶斯分类器并计算分类错误率
datasets = [(X1_train, X1_test, y1_train, y1_test, '数据集1 (高分离度)'),
            (X2_train, X2_test, y2_train, y2_test, '数据集2 (低分离度)')]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for i, (X_train, X_test, y_train, y_test, title) in enumerate(datasets):
    params = fit_gaussian_bayes(X_train, y_train)
    y_pred = predict_gaussian_bayes(X_test, params)
    error_rate = np.mean(y_pred != y_test)
    print(f'{title} 分类错误率: {error_rate:.3f}')
    plot_decision_boundary(np.vstack((X_train, X_test)),
                           np.hstack((y_train, y_test)),
                           params, axes[i], f'{title} 贝叶斯决策边界')

plt.tight_layout()
plt.savefig('out/实验四_贝叶斯决策边界.png', dpi=100, bbox_inches='tight')
plt.close()
print('贝叶斯分类决策边界图已保存: out/实验四_贝叶斯决策边界.png')
# ============================================================

print('提示：可参考实验一的代码结构')

# ============================================================
# 示例：可视化数据分布
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 数据集1
axes[0].scatter(X1[y1==0, 0], X1[y1==0, 1], c='red', label='类别0', alpha=0.6, edgecolors='k')
axes[0].scatter(X1[y1==1, 0], X1[y1==1, 1], c='blue', label='类别1', alpha=0.6, edgecolors='k')
axes[0].set_title('数据集1 (高分离度)')
axes[0].set_xlabel('特征1')
axes[0].set_ylabel('特征2')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 数据集2
axes[1].scatter(X2[y2==0, 0], X2[y2==0, 1], c='red', label='类别0', alpha=0.6, edgecolors='k')
axes[1].scatter(X2[y2==1, 0], X2[y2==1, 1], c='blue', label='类别1', alpha=0.6, edgecolors='k')
axes[1].set_title('数据集2 (低分离度)')
axes[1].set_xlabel('特征1')
axes[1].set_ylabel('特征2')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('out/实验四_数据分布.png', dpi=100, bbox_inches='tight')
plt.close()
print('\n数据分布图已保存: out/实验四_数据分布.png')

print('\n'+'='*60)
print('数据准备完成！请实现分类算法。')
print('='*60)
