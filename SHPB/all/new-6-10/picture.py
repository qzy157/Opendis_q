# -*- coding: utf-8 -*-
"""
SHPB 十组实验数据对比绘图

图1：十组工程应力-应变曲线
图2：十组工程应变率-时间曲线

功能：
1. 使用20个独立的绝对路径读取数据。
2. 对每组应力-应变曲线进行纵向平移，使初始应力为0。
3. 同一编号的试样在两张图中使用相同的颜色。
4. 图片保存至当前.py文件所在目录。
5. 不修改原始DAT文件。
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# 一、应力-应变数据绝对路径（10个）
# ==================================================

STRESS_FILES = {
    6: r"C:\Users\HP\workplace\Opendis_q\SHPB\6\output\eng_stress_strain.dat",
    7: r"C:\Users\HP\workplace\Opendis_q\SHPB\7\output\eng_stress_strain.dat",
    8: r"C:\Users\HP\workplace\Opendis_q\SHPB\8\output\eng_stress_strain.dat",
    9: r"C:\Users\HP\workplace\Opendis_q\SHPB\9\output\eng_stress_strain.dat",
    10: r"C:\Users\HP\workplace\Opendis_q\SHPB\10\output\eng_stress_strain.dat",
}


# ==================================================
# 二、应变率-时间数据绝对路径（10个）
# ==================================================

RATE_FILES = {
    6: r"C:\Users\HP\workplace\Opendis_q\SHPB\6\output\strainrate_time.dat",
    7: r"C:\Users\HP\workplace\Opendis_q\SHPB\7\output\strainrate_time.dat",
    8: r"C:\Users\HP\workplace\Opendis_q\SHPB\8\output\strainrate_time.dat",
    9: r"C:\Users\HP\workplace\Opendis_q\SHPB\9\output\strainrate_time.dat",
    10: r"C:\Users\HP\workplace\Opendis_q\SHPB\10\output\strainrate_time.dat",
}


# ==================================================
# 三、输出路径及绘图参数
# ==================================================

# 输出到当前.py文件所在目录
OUT_DIR = Path(__file__).resolve().parent

OUT_STRESS = OUT_DIR / "stress_strain.png"
OUT_RATE = OUT_DIR / "strainrate_time.png"

# 图片分辨率
DPI = 300

# 图片尺寸
FIG_SIZE = (8, 6)

# 曲线线宽
LINE_WIDTH = 1.5

# 是否进行应力零点修正
# True：每条应力-应变曲线的初始应力平移至0
# False：保留原始应力-应变曲线
STRESS_ZERO_CORRECTION = True

# 十组数据使用十种不同颜色
COLORS = plt.get_cmap("tab10")


# ==================================================
# 四、读取DAT数据
# ==================================================

def read_data(file_path):
    """
    读取两列DAT数据。
    自动跳过以#开头的表头。
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在：{file_path}")

    data = np.loadtxt(
        file_path,
        comments="#",
        ndmin=2
    )

    if data.shape[0] == 0 or data.shape[1] < 2:
        raise ValueError(f"数据为空或不足两列：{file_path}")

    x = data[:, 0]
    y = data[:, 1]

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError(f"数据包含NaN或无穷大：{file_path}")

    return x, y


# ==================================================
# 五、绘制十组应力-应变曲线
# ==================================================

def plot_stress_strain():

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    print("\n========== 读取应力-应变数据 ==========")

    for i, file_path in STRESS_FILES.items():

        try:

            # 读取工程应变和工程应力
            strain, stress = read_data(file_path)

            # --------------------------------------
            # 应力零点修正（纵向平移）
            # --------------------------------------

            if STRESS_ZERO_CORRECTION:

                # 获取当前曲线的第一个应力值
                initial_stress = stress[0]

                # 所有应力值减去第一个应力值
                stress = stress - initial_stress

                print(
                    f"第{i:2d}组："
                    f"初始应力 = {initial_stress:.6f} MPa，"
                    f"修正后 = {stress[0]:.6f} MPa"
                )

            else:

                print(f"第{i:2d}组：读取成功，未进行平移")

            # --------------------------------------
            # 绘制应力-应变曲线
            # --------------------------------------

            ax.plot(
                strain * 100,
                stress,
                color=COLORS(i - 1),
                linewidth=LINE_WIDTH,
                label=f"{i}"
            )

        except (OSError, ValueError) as e:

            print(f"第{i}组应力-应变数据读取失败：{e}")

    # 坐标轴名称
    ax.set_xlabel(
        "Engineering strain (%)",
        fontsize=14
    )

    ax.set_ylabel(
        "Engineering stress (MPa)",
        fontsize=14
    )

    # 坐标轴刻度
    ax.tick_params(
        axis="both",
        labelsize=12,
        direction="in"
    )

    # 图例
    if ax.lines:
        ax.legend(
            fontsize=11,
            ncol=2,
            loc="best"
        )

    # 网格线
    ax.grid(True, alpha=0.25)

    # 自动调整图片布局
    fig.tight_layout()

    # 保存图片
    fig.savefig(
        OUT_STRESS,
        dpi=DPI,
        bbox_inches="tight"
    )

    print(f"\n成功绘制 {len(ax.lines)}/10 条应力-应变曲线")
    print(f"图片保存至：{OUT_STRESS}")


# ==================================================
# 六、绘制十组应变率-时间曲线
# ==================================================

def plot_strainrate_time():

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    print("\n========== 读取应变率-时间数据 ==========")

    for i, file_path in RATE_FILES.items():

        try:

            # 读取时间和工程应变率
            time, strain_rate = read_data(file_path)

            # --------------------------------------
            # 绘制应变率-时间曲线
            # 不进行任何平移修正
            # --------------------------------------

            ax.plot(
                time * 1e6,
                strain_rate,
                color=COLORS(i - 1),
                linewidth=LINE_WIDTH,
                label=f"{i}"
            )

            print(f"第{i:2d}组：应变率-时间数据读取成功")

        except (OSError, ValueError) as e:

            print(f"第{i}组应变率-时间数据读取失败：{e}")

    # 坐标轴名称
    ax.set_xlabel(
        r"Time ($\mu$s)",
        fontsize=14
    )

    ax.set_ylabel(
        r"Engineering strain rate ($s^{-1}$)",
        fontsize=14
    )

    # 坐标轴刻度
    ax.tick_params(
        axis="both",
        labelsize=12,
        direction="in"
    )

    # 图例
    if ax.lines:
        ax.legend(
            fontsize=11,
            ncol=2,
            loc="best"
        )

    # 网格线
    ax.grid(True, alpha=0.25)

    # 自动调整图片布局
    fig.tight_layout()

    # 保存图片
    fig.savefig(
        OUT_RATE,
        dpi=DPI,
        bbox_inches="tight"
    )

    print(f"\n成功绘制 {len(ax.lines)}/10 条应变率-时间曲线")
    print(f"图片保存至：{OUT_RATE}")


# ==================================================
# 七、主程序
# ==================================================

def main():

    # 绘制十组应力-应变曲线
    plot_stress_strain()

    # 绘制十组应变率-时间曲线
    plot_strainrate_time()

    print("\n========================================")
    print("绘图完成！")
    print(f"应力零点修正：{STRESS_ZERO_CORRECTION}")
    print(f"图片输出目录：{OUT_DIR}")
    print("输出图片1：stress_strain.png")
    print("输出图片2：strainrate_time.png")
    print("========================================")

    # 显示两张图片
    plt.show()


if __name__ == "__main__":
    main()