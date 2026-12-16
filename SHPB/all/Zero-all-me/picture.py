# -*- coding: utf-8 -*-
"""
SHPB 十组实验数据对比绘图

图1：十组工程应力-应变曲线（初始应力归零）
图2：十组工程应变率-时间曲线（初始应变率归零）

使用20个独立的绝对路径读取数据。
图片保存至当前.py文件所在目录。
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# 一、应力-应变数据绝对路径（10个）
# ==================================================

STRESS_FILES = {
    1: r"C:\Users\HP\workplace\Opendis_q\SHPB\1\output\eng_stress_strain.dat",
    2: r"C:\Users\HP\workplace\Opendis_q\SHPB\2\output\eng_stress_strain.dat",
    3: r"C:\Users\HP\workplace\Opendis_q\SHPB\3\output\eng_stress_strain.dat",
    4: r"C:\Users\HP\workplace\Opendis_q\SHPB\4\output\eng_stress_strain.dat",
    5: r"C:\Users\HP\workplace\Opendis_q\SHPB\5\output\eng_stress_strain.dat",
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
    1: r"C:\Users\HP\workplace\Opendis_q\SHPB\1\output\strainrate_time.dat",
    2: r"C:\Users\HP\workplace\Opendis_q\SHPB\2\output\strainrate_time.dat",
    3: r"C:\Users\HP\workplace\Opendis_q\SHPB\3\output\strainrate_time.dat",
    4: r"C:\Users\HP\workplace\Opendis_q\SHPB\4\output\strainrate_time.dat",
    5: r"C:\Users\HP\workplace\Opendis_q\SHPB\5\output\strainrate_time.dat",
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

DPI = 300
FIG_SIZE = (8, 6)
LINE_WIDTH = 1.5

# 十组数据使用十种不同颜色
COLORS = plt.get_cmap("tab10")


# ==================================================
# 四、读取数据
# ==================================================

def read_data(file_path):

    data = np.loadtxt(
        file_path,
        comments="#",
        ndmin=2
    )

    if data.shape[0] == 0 or data.shape[1] < 2:
        raise ValueError(f"数据为空或不足两列：{file_path}")

    return data[:, 0], data[:, 1]


# ==================================================
# 五、绘制应力-应变曲线
# ==================================================

def plot_stress_strain():

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    for i, file_path in STRESS_FILES.items():

        try:
            strain, stress = read_data(file_path)

            # ==========================================
            # 应力曲线纵向平移
            # 每组应力减去自身的第一个应力值
            # 使初始应力为0 MPa
            # ==========================================

            stress = stress - stress[0]

            # ==========================================

            ax.plot(
                strain * 100,
                stress,
                color=COLORS(i - 1),
                linewidth=LINE_WIDTH,
                label=f"{i}"
            )

            print(f"第{i}组应力-应变数据读取成功")

        except (OSError, ValueError) as e:
            print(f"第{i}组数据读取失败：{e}")

    ax.set_xlabel("Engineering strain (%)", fontsize=14)
    ax.set_ylabel("Engineering stress (MPa)", fontsize=14)

    ax.tick_params(axis="both", labelsize=12)

    if ax.lines:
        ax.legend(fontsize=11, ncol=2)

    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUT_STRESS,
        dpi=DPI,
        bbox_inches="tight"
    )

    print(f"应力-应变曲线保存至：{OUT_STRESS}")


# ==================================================
# 六、绘制应变率-时间曲线
# ==================================================

def plot_strainrate_time():

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    for i, file_path in RATE_FILES.items():

        try:
            time, strain_rate = read_data(file_path)

            # ==========================================
            # 应变率曲线纵向平移（新增部分）
            # 每组应变率减去自身的第一个应变率值
            # 使初始应变率为0 s^-1
            # ==========================================

            strain_rate = strain_rate - strain_rate[0]

            # ==========================================

            ax.plot(
                time * 1e6,
                strain_rate,
                color=COLORS(i - 1),
                linewidth=LINE_WIDTH,
                label=f"{i}"
            )

            print(f"第{i}组应变率-时间数据读取成功")

        except (OSError, ValueError) as e:
            print(f"第{i}组数据读取失败：{e}")

    ax.set_xlabel(r"Time ($\mu$s)", fontsize=14)
    ax.set_ylabel(r"Engineering strain rate ($s^{-1}$)",
                  fontsize=14)

    ax.tick_params(axis="both", labelsize=12)

    if ax.lines:
        ax.legend(fontsize=11, ncol=2)

    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUT_RATE,
        dpi=DPI,
        bbox_inches="tight"
    )

    print(f"应变率-时间曲线保存至：{OUT_RATE}")


# ==================================================
# 七、主程序
# ==================================================

def main():

    plot_stress_strain()
    plot_strainrate_time()

    print("\n绘图完成！")
    print(f"输出目录：{OUT_DIR}")

    plt.show()


if __name__ == "__main__":
    main()