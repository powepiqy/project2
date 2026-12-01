"""运行给定的数据/模型流水线，随后在 tasks.py 中完成绘图任务并生成图表。"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from tasks import plot_regions, plot_probabilities, plot_boundary_3d, plot_probability_3d


def main():
    # 解析命令行参数：--out 指定输出目录，--completed 用于校验是否还有未实现的绘图调用。
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--completed", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    # 读取鸢尾花数据：只取花瓣长度、花瓣宽度两列作为二维特征。
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target

    # 分层划分训练/验证集：105 条训练，45 条验证，固定随机种子保证可复现。
    train, val = train_test_split(np.arange(len(y)), test_size=.3,
                                  stratify=y, random_state=42)

    # 标准化器只在训练集上拟合，再复用于验证集和探针坐标（避免数据泄露）。
    scaler = StandardScaler().fit(X[train])

    # 构造探针网格（原始厘米单位），并摊平成 (探针数, 2) 的模型输入。
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]

    todo = 0   # 统计尚未实现（抛出 NotImplementedError）的绘图调用数
    jobs = []  # 待执行的绘图任务：(名称, 绘图函数, 图表类型)

    # 对比两个模型：逻辑回归（线性）与随机森林（非线性）。
    for name, model in [("logistic", LogisticRegression(max_iter=500)),
                        ("forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
        model.fit(scaler.transform(X[train]), y[train])
        p = model.predict_proba(scaler.transform(grid))
        # 按模型自身类别顺序取概率最大的类别，重塑回网格形状。
        region = model.classes_[p.argmax(1)].reshape(xx.shape)
        print(name, "validation accuracy",
              model.score(scaler.transform(X[val]), y[val]))

        # 注册两类绘图任务：决策区域图、逐类别概率云图。
        jobs.extend([
            (name + "_regions",
             lambda ax, r=region: plot_regions(ax, xx, yy, r, X, y), "2d"),
            (name + "_probabilities",
             lambda axes, p=p: plot_probabilities(
                 axes, xx, yy, p.reshape(*xx.shape, -1), iris.target_names),
             "panels")
        ])

    # 三维二分类：去掉 setosa，取花萼宽度、花瓣长度、花瓣宽度三列；
    # 直接在原始厘米单位上拟合，不做标准化，也不做留出划分。
    mask = y > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)

    jobs.extend([
        ("boundary_3d", lambda ax: plot_boundary_3d(ax, model3, X3, y3), "3d"),
        ("probability_3d", lambda ax: plot_probability_3d(ax, model3, X3, y3), "3d")
    ])

    # 依次执行所有绘图任务，按图表类型创建对应坐标系并保存图片。
    for name, draw, kind in jobs:
        if kind == "panels":
            fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        elif kind == "3d":
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(projection="3d")
        else:
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")

        try:
            draw(ax)
            fig.savefig(args.out / (name + ".png"), dpi=160)
            print("SAVED", name)
        except NotImplementedError as exc:
            todo += 1
            print("TODO", exc)
        finally:
            plt.close(fig)

    print("Unfinished plotting calls:", todo)
    # 带 --completed 校验时，若仍有未实现调用则以退出码 1 失败，否则成功退出。
    raise SystemExit(1 if args.completed and todo else 0)


if __name__ == "__main__":
    main()
