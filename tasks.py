"""完成四个可视化任务。绘图与模型训练保持分离。

本项目约定
----------
* 三个鸢尾花类别编码为：0 = setosa（山鸢尾），1 = versicolor（变色鸢尾），
  2 = virginica（维吉尼亚鸢尾）。
* 深色实心点表示实测花朵；浅色底纹表示模型预测的类别区域。
* 二维对比使用花瓣长度 x3 和花瓣宽度 x4，单位均为厘米。
* 三维二分类模型使用花萼宽度 x2、花瓣长度 x3、花瓣宽度 x4。
* 模型拟合放在 ``main.py`` 中完成；这里的每个函数只接收已训练好的模型，
  在给定的坐标轴上绘图，从而保证绘图代码可复用。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# 配置中文字体，避免图中中文显示为方块；axes.unicode_minus 让负号正常显示。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# 全局样式常量
# ---------------------------------------------------------------------------

# 实测花朵所用的深色标记颜色。
POINT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
# 预测类别区域所用的浅色底纹。
REGION_COLORS = ["#cfe3f5", "#fde2cd", "#cdebd8"]

POINT_CMAP = ListedColormap(POINT_COLORS)
REGION_CMAP = ListedColormap(REGION_COLORS)

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


# ---------------------------------------------------------------------------
# 任务 1，课件 43–46 页 —— 二维决策区域
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """在预测区域背景上叠加实测花朵。

    参数
    ----------
    ax : matplotlib.axes.Axes
        用于绘图的二维坐标轴。
    xx, yy : np.ndarray
        探针网格的坐标矩阵，单位为厘米。
    region : np.ndarray
        每个探针位置预测出的类别编号，形状与 ``xx.shape`` 相同。
    X : np.ndarray
        实测花朵，列为 ``[花瓣长度, 花瓣宽度]``。
    y : np.ndarray
        每朵实测花的真实类别编号。

    背景 ``contourf`` 显示模型在每个探针处的预测；上层 ``scatter`` 显示
    真实标签。当某个点的标记颜色与背景底纹不一致时，即表示模型分错了。
    """
    # 离散填充：边界设在相邻整数标签的中点，使 0/1/2 各自占据一个色块。
    ax.contourf(xx, yy, region,
                levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=REGION_CMAP, alpha=0.9, zorder=1)

    # 实测花朵置于顶层，加细黑边以便在浅色背景上依然清晰可见。
    # zorder 保证点画在区域填充之上。
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINT_CMAP,
               edgecolors="black", linewidths=0.5, s=28, zorder=3,
               label="实测类别")

    ax.set_xlabel("花瓣长度 (cm)")
    ax.set_ylabel("花瓣宽度 (cm)")
    ax.set_title("预测区域与实测类别")

    # 为每个类别手动生成一个图例句柄（contourf 本身不会按类别标注）。
    handles = [plt.Line2D([0], [0], marker="o", linestyle="",
                          markerfacecolor=POINT_COLORS[k],
                          markeredgecolor="black", markersize=7,
                          label=CLASS_NAMES[k])
               for k in range(3)]
    ax.legend(handles=handles, loc="upper left", title="实测类别")


# ---------------------------------------------------------------------------
# 任务 1，课件 47–49 页 —— 每个类别的概率云图
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """每个物种一张概率子图，共用 0–1 的统一色标。

    参数
    ----------
    axes : 坐标轴序列
        每个类别对应一个二维坐标轴。
    xx, yy : np.ndarray
        探针网格坐标矩阵，单位为厘米。
    probabilities : np.ndarray
        ``predict_proba`` 的输出，重塑为 ``(*xx.shape, 类别数)``。
    class_names : 字符串序列
        按模型自身 ``classes_`` 顺序排列的类别显示名。

    所有子图保持相同的 0–1 色标，这样三张图才可比较：亮黄色始终代表
    “置信度接近 1.0”，紫色代表“接近 0.0”。
    """
    # 每个子图使用相同的等高线层级 => 色标含义在各处一致。
    levels = np.linspace(0.0, 1.0, 21)

    for k, ax in enumerate(axes):
        # 按模型给出的类别顺序，把概率列与物种一一对应。
        prob_k = probabilities[..., k]

        im = ax.contourf(xx, yy, prob_k, levels=levels,
                         cmap="viridis", vmin=0.0, vmax=1.0, zorder=1)
        ax.set_xlabel("花瓣长度 (cm)")
        ax.set_ylabel("花瓣宽度 (cm)")
        ax.set_title(f"P({class_names[k]})")

        # 每个子图挂一条固定 0–1 的色标，刻度使量纲明确。
        cbar = fig_colorbar(im, ax)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_label("预测概率")


def fig_colorbar(im, ax):
    """为 ``ax`` 附加色标，避免子图被压缩得过于不均。"""
    return ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ---------------------------------------------------------------------------
# 任务 2，课件 50–52 页 —— 二分类三维决策平面
# ---------------------------------------------------------------------------
def plot_boundary_3d(ax, model, X, y):
    """绘制实测二分类花朵以及线性的 0.5 决策平面。

    二分类逻辑回归的得分为 ``s = w2*x2 + w3*x3 + w4*x4 + b``，当
    ``s > 0`` 时预测为 virginica。平局 ``s = 0`` 对应特征空间中的一个平面；
    固定 x2 和 x3，即可解出每个网格点对应的 x4，再用 ``plot_surface`` 画平面。

    参数
    ----------
    model : LogisticRegression
        在原始厘米单位特征上拟合得到，类别为 ``[1, 2]``。
    X : np.ndarray
        列为 ``[花萼宽度, 花瓣长度, 花瓣宽度]``。
    y : np.ndarray
        真实标签（1 = versicolor，2 = virginica）。
    """
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 实测花朵：橙色 versicolor，绿色 virginica。
    versicolor = y == 1
    virginica = y == 2
    ax.scatter(X[versicolor, 0], X[versicolor, 1], X[versicolor, 2],
               c="#ff7f0e", edgecolors="black", linewidths=0.5, s=28,
               label="Versicolor（实测）", zorder=3)
    ax.scatter(X[virginica, 0], X[virginica, 1], X[virginica, 2],
               c="#2ca02c", edgecolors="black", linewidths=0.5, s=28,
               label="Virginica（实测）", zorder=3)

    # 在观测取值范围内建 (x2, x3) 网格，再由 s = 0 解出
    # x4 = -(w2*x2 + w3*x3 + b) / w4。
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 20)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
    x2_grid, x3_grid = np.meshgrid(x2, x3)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4

    ax.plot_surface(x2_grid, x3_grid, x4_grid,
                    color="gray", alpha=0.35, edgecolor="gray",
                    linewidth=0.3, zorder=1)

    ax.set_xlabel("x2 · 花萼宽度 (cm)")
    ax.set_ylabel("x3 · 花瓣长度 (cm)")
    ax.set_zlabel("x4 · 花瓣宽度 (cm)")
    ax.set_title("二分类决策边界，P(virginica) = 0.5")
    ax.legend(loc="upper left")


# ---------------------------------------------------------------------------
# 任务 3，课件第 53 页 —— 三维空间中的概率分布
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """用三维探针网格按 P(virginica) 上色，固定 0–1 色标。

    ``model.classes_`` 为 ``[1, 2]``，因此 ``predict_proba`` 的第 1 列就是
    ``q = P(virginica)``。每个探针用该 q 值着色；实测花朵以带轮廓的标记叠在
    最上层。
    """
    # 在观测特征取值范围内生成规则的三维探针网格。
    n2, n3, n4 = 11, 15, 11
    g2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n2)
    g3 = np.linspace(X[:, 1].min(), X[:, 1].max(), n3)
    g4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n4)
    g2g, g3g, g4g = np.meshgrid(g2, g3, g4, indexing="ij")
    probes = np.c_[g2g.ravel(), g3g.ravel(), g4g.ravel()]

    # classes_ = [1, 2]  =>  第 1 列为 P(virginica)。
    prob = model.predict_proba(probes)
    q = prob[:, 1]

    # 小方形探针，按 virginica 概率着色。
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2],
                    c=q, cmap="viridis", vmin=0.0, vmax=1.0,
                    marker="s", s=14, alpha=0.8, zorder=1)

    # 实测花朵置于顶层，保持类别化显示，便于把真实测量与虚拟探针区分开。
    versicolor = y == 1
    virginica = y == 2
    ax.scatter(X[versicolor, 0], X[versicolor, 1], X[versicolor, 2],
               c="#ff7f0e", edgecolors="black", linewidths=0.5, s=28,
               label="versicolor（实测）", zorder=3)
    ax.scatter(X[virginica, 0], X[virginica, 1], X[virginica, 2],
               c="#2ca02c", edgecolors="black", linewidths=0.5, s=28,
               label="virginica（实测）", zorder=3)

    ax.set_xlabel("x2 · 花萼宽度 (cm)")
    ax.set_ylabel("x3 · 花瓣长度 (cm)")
    ax.set_zlabel("x4 · 花瓣宽度 (cm)")
    ax.set_title("三维探针网格上的 P(virginica)")
    ax.legend(loc="upper left")

    cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_label("探针处 P(virginica)")


# ---------------------------------------------------------------------------
# 任务 4，课件 54–57 页 —— 保存状态回放的可选钩子函数
# ---------------------------------------------------------------------------
def draw_frame(ax, state, grid, shape, X, y):
    """绘制保存线性模型回放中的一帧。

    参数
    ----------
    state : 元组 (np.ndarray, np.ndarray)
        某个 epoch 的 ``(权重, 偏置)``；``weights`` 形状 ``(2, 3)``，
        ``biases`` 形状 ``(3,)``。
    grid : 元组 (np.ndarray, np.ndarray)
        ``(标准化探针, 原始探针)``。``std_probes`` 已用拟合好的标准化器
        变换，喂给保存的线性模型；``raw_probes``（厘米单位）提供
        ``contourf`` 所需的网格坐标。
    shape : 元组 (int, int)
        将预测结果重塑回一张图所用的 ``(行数, 列数)``。
    X : np.ndarray
        实测花朵，原始厘米单位，列为 ``[长度, 宽度]``。
    y : np.ndarray
        真实类别标签。

    第 k 类得分为 ``std_probes @ W[:, k] + b[k]``；获胜类别取 ``argmax``。
    这里不做任何重新训练——直接复用保存的 (W, b)。
    """
    weights, biases = state
    std_probes, raw_probes = grid

    scores = std_probes @ weights + biases          # 形状 (探针数, 3)
    labels = scores.argmax(axis=1).reshape(shape)

    xx = raw_probes[:, 0].reshape(shape)
    yy = raw_probes[:, 1].reshape(shape)

    ax.contourf(xx, yy, labels,
                levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=REGION_CMAP, alpha=0.9, zorder=1)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=POINT_CMAP,
               edgecolors="black", linewidths=0.5, s=24, zorder=3)
    ax.set_xlabel("花瓣长度 (cm)")
    ax.set_ylabel("花瓣宽度 (cm)")
