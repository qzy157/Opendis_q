# -*- coding: utf-8 -*-
"""
分离式霍普金森压杆（SHPB）实验数据处理

材料：镍单晶
实际试样尺寸：4.03 × 5.04 × 5.04 mm
压缩方向长度：4.03 mm
压缩面面积：25.4016 mm²

计算方法：
    反射波和透射波双波法

参考：
    数据处理.docx
    GB/T 34108-2017

压缩应力、压缩应变取正值。

输出：
    图1：原始波形及三波起点
    图2：移波后的三波信号
    图3：电路标定电压
    图4：工程应变速率-时间曲线
    图5：工程应力-应变曲线
    图6：动态应力平衡检验
    图7：应力-时间对比
    图8：动态应力平衡误差

    strainrate_time.dat
    eng_stress_strain.dat
"""

import os
import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# 一、文件路径设置
# ==================================================

# 原始实验波形
RAW_FILE = r"C:\Users\HP\workplace\Opendis_q\SHPB\5\5-11.11.txt"

# D-Wave工程应力-应变数据
REF_STRESS_FILE = r"C:\Users\HP\workplace\Opendis_q\SHPB\5\5-eng_stress.DAT"

# D-Wave工程应变速率-时间数据
REF_RATE_FILE = r"C:\Users\HP\workplace\Opendis_q\SHPB\5\5-strainrate-2670.DAT"

# 实际电路标定文件（按物理压杆对应，不按CH编号）
BD1_FILE = r"C:\Users\HP\workplace\Opendis_q\SHPB\5\BD1-1.998.txt"
BD2_FILE = r"C:\Users\HP\workplace\Opendis_q\SHPB\5\bd2_2.12.txt"

# 获取当前Python文件所在的目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 在Python文件所在目录下创建output文件夹
OUT_DIR = os.path.join(BASE_DIR, "output")

# 如果output文件夹不存在，则自动创建
os.makedirs(OUT_DIR, exist_ok=True)


# ==================================================
# 二、实际压杆参数
# ==================================================

# 压杆纵波波速，m/s
C_B = 4950.0

# 压杆弹性模量，Pa
E_B = 195000.0 * 1e6

# 入射杆直径，m
D_I = 14.5e-3

# 透射杆直径，m
D_T = 14.5e-3

# 入射杆截面积，m²
A_I = np.pi * D_I**2 / 4.0

# 透射杆截面积，m²
A_T = np.pi * D_T**2 / 4.0


# ==================================================
# 三、镍单晶试样实际尺寸
# ==================================================

# 压缩方向初始长度，m
L0 = 4.03e-3

# 压缩面实际宽度，m
WIDTH = 5.04e-3

# 压缩面实际高度，m
HEIGHT = 5.04e-3

# 试样实际初始截面积，m²
A_S = WIDTH * HEIGHT

# 等效圆柱直径，m
# 用于D-Wave软件参数设置
D_EQ = np.sqrt(4.0 * A_S / np.pi)

# 试样纵波波速，m/s
# 暂时采用Word中的参考参数
C_S = 6160.0


# ==================================================
# 四、应变片位置参数
# ==================================================

# 以下距离来自Word示例，尚未确认
# 仅用于理论传播时间计算及对比

# 入射杆应变片距试样距离，m
A1 = 0.985 / 2.0

# 透射杆应变片距试样距离，m
A2 = 0.787 / 2.0


# ==================================================
# 五、电路标定参数
# ==================================================

# 应变片电阻，Ω
RG1 = 240.0
RG2 = 240.0

# 应变片灵敏度系数
K1 = 2.08
K2 = 2.08

# 并联标定电阻，Ω
RC1 = 30000.0
RC2 = 30000.0

# 并联标定引起的电阻变化量，Ω
DELTA_R1 = RG1**2 / (RG1 + RC1)
DELTA_R2 = RG2**2 / (RG2 + RC2)

# 实际标定文件的基线区间及平台区间
# 单位：μs
CAL_BASELINE_US = (-128.0, -6.0)
CAL_PLATEAU_US = (20.0, 100.0)
CAL_TIME_FACTOR = 1.0  # 标定文件时间单位为s


# ==================================================
# 六、数据处理参数
# ==================================================

# 原始TXT时间单位转换系数
# 原始时间为s时取1.0
# 原始时间为μs时取1e-6
RAW_TIME_FACTOR = 1.0

# 前100个数据点用于计算基线
BASELINE_POINTS = 100

# 峰值比例
PEAK_RATIO = 0.10

# 取阈值点及后8个点进行线性拟合
FIT_POINTS = 9
INCIDENT_PEAK_RATIO = 0.10
REFLECTED_PEAK_RATIO = 0.10
TRANSMITTED_PEAK_RATIO = 0.10
INCIDENT_FIT_POINTS = 9
REFLECTED_FIT_POINTS = 9
TRANSMITTED_FIT_POINTS = 9
# physical: 统一到试样入射端时间； onset: 原有独立起点对齐
ALIGN_MODE = "onset"
# 正值表示透射波提前，仅用于诊断
TRANSMITTED_SHIFT_US = 0.0

# 三波起点搜索范围，μs
INCIDENT_SEARCH_US = (-30.0, 100.0)

REFLECTED_SEARCH_US = (170.0, 215.0)

TRANSMITTED_SEARCH_US = (180.0, 270.0)

# 三波起点确定方式
#
# auto   ：根据实际波形自动识别
# theory ：根据Word传播时间公式计算
# manual ：手动指定起点
START_MODE = "auto"

# 手动指定起点，μs
MANUAL_T_I_US = -5.0
MANUAL_T_R_US = 185.0
MANUAL_T_T_US = 189.0

# 完整三波显示时间，μs
WAVE_DURATION_US = 100.0

# 有效加载时间，μs
# 根据之前波形暂时选择30μs
EFFECTIVE_DURATION_US = 30.0

# 动态应力平衡参考误差阈值
# 仅用于诊断，不自动删除数据
BALANCE_TOLERANCE = 0.05

# 实验参数是否全部确认
PARAMETERS_CONFIRMED = False


# ==================================================
# 七、D-Wave参考数据设置
# ==================================================

# D-Wave应力单位为MPa
REF_STRESS_FACTOR = 1.0

# D-Wave应变为无量纲
REF_STRAIN_FACTOR = 1.0

# D-Wave时间单位为s
# 如果是μs，则修改为1e-6
REF_TIME_FACTOR = 1.0

# D-Wave应变速率单位为s^-1
REF_RATE_FACTOR = 1.0

# 是否将D-Wave时间起点移至0
REF_TIME_ZERO = True

# 是否修正旧D-Wave数据的几何参数
#
# False：使用重新导出的正确尺寸数据
# True ：对旧数据进行几何比例换算
CORRECT_REF_GEOMETRY = False

# 原始D-Wave试样直径，mm
REF_ORIGINAL_D0_MM = 4.0

# 原始D-Wave试样长度，mm
REF_ORIGINAL_L0_MM = 4.0


# ==================================================
# 八、绘图参数
# ==================================================

DPI = 300

SHOW_FIGURES = True

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 13
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["legend.frameon"] = False
plt.rcParams["figure.dpi"] = 120


# ==================================================
# 九、读取原始TXT数据
# ==================================================

def read_raw_data(file_path):

    rows = []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) != 4:
                continue

            try:
                rows.append([float(x) for x in parts])

            except ValueError:
                continue

    data = np.asarray(rows, dtype=float)

    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError("原始TXT文件格式错误。")

    if len(data) < BASELINE_POINTS + FIT_POINTS:
        raise ValueError("原始数据点数不足。")

    if not np.all(np.isfinite(data)):
        raise ValueError("原始数据存在无效数值。")

    t1 = data[:, 0] * RAW_TIME_FACTOR
    ch1 = data[:, 1]

    t2 = data[:, 2] * RAW_TIME_FACTOR
    ch2 = data[:, 3]

    if np.any(np.diff(t1) <= 0):
        raise ValueError("CH1时间必须严格递增。")

    if np.any(np.diff(t2) <= 0):
        raise ValueError("CH2时间必须严格递增。")

    return t1, ch1, t2, ch2


# ==================================================
# 十、读取D-Wave参考DAT数据
# ==================================================

def read_reference_data(file_path):

    rows = []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line in f:

            parts = line.replace(",", " ").split()

            if len(parts) < 2:
                continue

            try:

                x = float(parts[0])
                y = float(parts[1])

                if np.isfinite(x) and np.isfinite(y):
                    rows.append([x, y])

            except ValueError:
                continue

    data = np.asarray(rows, dtype=float)

    if data.ndim != 2 or data.shape[1] != 2:

        raise ValueError(
            f"无法读取参考DAT文件：{file_path}"
        )

    return data[:, 0].copy(), data[:, 1].copy()


# ==================================================
# 十一、计算基线电压
# ==================================================

def calculate_baseline(voltage):

    baseline = np.mean(
        voltage[:BASELINE_POINTS]
    )

    noise_std = np.std(
        voltage[:BASELINE_POINTS],
        ddof=1
    )

    corrected_voltage = voltage - baseline

    return baseline, noise_std, corrected_voltage


# ==================================================
# 十二、确定三波起点
# ==================================================

def find_wave_start(
    time,
    voltage,
    baseline,
    noise_std,
    search_us,
    polarity,
    wave_name,
    use_word_method=False,
    peak_ratio=PEAK_RATIO,
    fit_points=FIT_POINTS
):
    """
    入射波起点采用Word中的方法：

    1. 确定电压峰值
    2. 寻找峰值10%对应的数据点
    3. 取该点及后8个数据点
    4. 进行线性拟合
    5. 与基线相交确定起点

    反射波和透射波采用类似方法自动识别。
    """

    indices = np.where(
        (time >= search_us[0] * 1e-6)
        & (time <= search_us[1] * 1e-6)
    )[0]

    if len(indices) < fit_points:

        raise ValueError(
            f"{wave_name}搜索范围内数据不足。"
        )

    if use_word_method:

        signal = polarity * voltage

        fit_baseline = polarity * baseline

    else:

        signal = polarity * (voltage - baseline)

        fit_baseline = 0.0

    peak_index = indices[
        np.argmax(signal[indices])
    ]

    peak_value = signal[peak_index]

    if peak_value - fit_baseline <= 0:

        raise ValueError(
            f"{wave_name}未检测到有效波形。"
        )

    threshold = fit_baseline + peak_ratio * (peak_value - fit_baseline)

    if not use_word_method:

        threshold = max(
            threshold,
            3.0 * noise_std
        )

    candidates = indices[
        (indices <= peak_index)
        & (signal[indices] >= threshold)
    ]

    if len(candidates) == 0:

        raise ValueError(
            f"{wave_name}无法确定阈值点。"
        )

    index_star = candidates[0]

    fit_end = index_star + fit_points

    if fit_end > len(time):

        raise ValueError(
            f"{wave_name}拟合数据点不足。"
        )

    if fit_end - 1 > indices[-1]:

        raise ValueError(
            f"{wave_name}拟合区间超出搜索范围。"
        )

    fit_time_us = time[index_star:fit_end] * 1e6

    fit_voltage = signal[index_star:fit_end]

    slope, intercept = np.polyfit(
        fit_time_us,
        fit_voltage,
        1
    )

    if slope <= 0:

        raise ValueError(
            f"{wave_name}拟合斜率异常，"
            "请检查搜索范围或采用手动起点。"
        )

    # 拟合直线与基线的交点
    t_start_us = (
        fit_baseline - intercept
    ) / slope

    t_start = t_start_us * 1e-6

    # 拟合优度R²
    fitted = slope * fit_time_us + intercept

    ss_res = np.sum(
        (fit_voltage - fitted)**2
    )

    ss_tot = np.sum(
        (fit_voltage - np.mean(fit_voltage))**2
    )

    r_squared = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else 0.0
    )

    print(f"\n========== {wave_name}起点 ==========")

    print(f"峰值：{peak_value:.8f} V")

    print(f"识别阈值：{threshold:.8f} V")

    print(
        f"阈值对应时间："
        f"{time[index_star] * 1e6:.4f} μs"
    )

    print(f"拟合斜率：{slope:.8f} V/μs")

    print(f"拟合截距：{intercept:.8f} V")

    print(f"拟合优度R²：{r_squared:.6f}")

    print(f"拟合起点：{t_start_us:.4f} μs")

    if r_squared < 0.90:

        print(
            "警告：上升段拟合质量较低，"
            "需要人工检查。"
        )

    if not time[0] <= t_start <= time[-1]:

        raise ValueError(
            f"{wave_name}拟合起点超出数据范围。"
        )

    if (
        t_start_us < search_us[0] - 10.0
        or t_start_us > time[index_star] * 1e6
    ):

        raise ValueError(
            f"{wave_name}外推起点异常。"
        )

    return t_start


# ==================================================
# 十三、计算理论传播时间
# ==================================================

def calculate_theoretical_start(t_I):

    # 反射波理论起点
    t_R = t_I + 2.0 * A1 / C_B

    # 透射波理论起点
    t_T = (
        t_I
        + (A1 + A2) / C_B
        + L0 / C_S
    )

    return t_R, t_T


# ==================================================
# 十四、三波离散数据点移波
# ==================================================

def align_waves(
    t1,
    ch1,
    t2,
    ch2,
    t_I,
    t_R,
    t_T,
    dt
):

    if ALIGN_MODE == "physical":
        # t=0 为入射波到达试样入射端；保留试样内部传播延迟。
        qI = t_I
        qR = t_I + 2 * A1 / C_B
        qT = t_I + (A1 + A2) / C_B
    elif ALIGN_MODE == "onset":
        qI, qR, qT = t_I, t_R, t_T
    else:
        raise ValueError("ALIGN_MODE 必须为 physical 或 onset")
    qT += TRANSMITTED_SHIFT_US * 1e-6
    end = min(WAVE_DURATION_US * 1e-6, t1[-1]-qI,
              t1[-1]-qR, t2[-1]-qT, t_R-qI-dt)
    if any(q < t[0] for q,t in [(qI,t1),(qR,t1),(qT,t2)]) or end < dt:
        raise ValueError("移波超出原始数据范围")
    time = np.arange(int(np.floor(end/dt + 1e-8))+1)*dt
    print(f"移波模式：{ALIGN_MODE}；透射波诊断提前量：{TRANSMITTED_SHIFT_US} μs")
    print(f"实际采样起点 I/R/T：{qI*1e6:.3f}, {qR*1e6:.3f}, {qT*1e6:.3f} μs")
    return (time, np.interp(qI+time,t1,ch1),
            np.interp(qR+time,t1,ch1), np.interp(qT+time,t2,ch2),
            qI,qR,qT)


# ==================================================
# 十五、电压转换为压杆应变
# ==================================================

def voltage_to_strain(
    voltage_I,
    voltage_R,
    voltage_T,
    u0_i,
    u0_r,
    u0_t
):
    """
    Word中修订后的公式（4）：

    strain = (1/K) * (delta_R/R0) * (U/U0)
    """

    if min(u0_i, u0_r, u0_t) <= 0:

        raise ValueError("标定电压必须大于0。")

    coef_I = DELTA_R1 / (
        K1 * RG1 * u0_i
    )

    coef_R = DELTA_R1 / (
        K1 * RG1 * u0_r
    )

    coef_T = DELTA_R2 / (
        K2 * RG2 * u0_t
    )

    strain_I = coef_I * voltage_I

    strain_R = coef_R * voltage_R

    strain_T = coef_T * voltage_T

    print("\n========== 电压-应变转换 ==========")

    print(f"入射波转换系数：{coef_I:.10e} /V")

    print(f"反射波转换系数：{coef_R:.10e} /V")

    print(f"透射波转换系数：{coef_T:.10e} /V")

    return strain_I, strain_R, strain_T


# ==================================================
# 十六、梯形积分计算工程应变
# ==================================================

def calculate_strain(time, strain_rate):

    strain = np.zeros_like(strain_rate)

    increments = (
        0.5
        * (
            strain_rate[1:]
            + strain_rate[:-1]
        )
        * np.diff(time)
    )

    strain[1:] = np.cumsum(increments)

    return strain


# ==================================================
# 十七、双波法计算
# ==================================================

def calculate_two_wave(
    time,
    strain_R,
    strain_T
):
    """
    反射波和透射波双波法。

    工程应变速率：
        strain_rate = -2 * C_B / L0 * strain_R

    工程应变：
        对工程应变速率进行时间积分

    工程应力：
        stress = E_B * A_T / A_S * strain_T

    压缩应力和压缩应变取正值。
    """

    # 工程应变速率，s^-1
    strain_rate = (
        -2.0 * C_B / L0 * strain_R
    )

    # 工程应变，无量纲
    strain = calculate_strain(
        time,
        strain_rate
    )

    # 工程应力，MPa
    stress = (
        E_B * A_T / A_S * strain_T
    ) / 1e6

    return strain_rate, strain, stress


# ==================================================
# 十八、图片保存函数
# ==================================================

def save_figure(fig, filename):

    output_path = os.path.join(
        OUT_DIR,
        filename
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight"
    )

    print(f"图片已保存：{output_path}")

    if not SHOW_FIGURES:

        plt.close(fig)


# ==================================================
# 十九、图1：原始波形及三波起点
# ==================================================

def plot_raw_wave(
    t1,
    ch1,
    t2,
    ch2,
    t_I,
    t_R,
    t_T
):

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        t1 * 1e6,
        ch1,
        color="black",
        linewidth=1.3,
        label="Incident bar (CH1)"
    )

    ax.plot(
        t2 * 1e6,
        ch2,
        color="red",
        linewidth=1.3,
        label="Transmission bar (CH2)"
    )

    ax.axvline(
        t_I * 1e6,
        color="black",
        linestyle="--",
        label="Incident start"
    )

    ax.axvline(
        t_R * 1e6,
        color="green",
        linestyle="--",
        label="Reflected start"
    )

    ax.axvline(
        t_T * 1e6,
        color="blue",
        linestyle="--",
        label="Transmitted start"
    )

    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel("Voltage (V)")

    ax.legend()

    save_figure(fig, "01_raw_wave.png")


# ==================================================
# 二十、图2：移波后的三波信号
# ==================================================

def plot_aligned_waves(
    time,
    voltage_I,
    voltage_R,
    voltage_T
):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        time * 1e6,
        voltage_I,
        color="black",
        linewidth=1.5,
        label="Incident wave"
    )

    ax.plot(
        time * 1e6,
        voltage_R,
        color="red",
        linewidth=1.5,
        label="Reflected wave"
    )

    ax.plot(
        time * 1e6,
        voltage_T,
        color="blue",
        linewidth=1.5,
        label="Transmitted wave"
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=0.8
    )

    ax.axvline(
        EFFECTIVE_DURATION_US,
        color="gray",
        linestyle=":",
        label="Selected loading end"
    )

    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel("Voltage (V)")

    ax.legend()

    save_figure(fig, "02_aligned_waves.png")


# ==================================================
# 二十一、图3：电路标定电压
# ==================================================

def read_calibration_data(file_path):
    """读取独立的两列标定文件：时间(s)、电压(V)。"""
    rows = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2 or len(data) < 4:
        raise ValueError(f"标定文件数据不足或格式错误：{file_path}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"标定文件存在无效数值：{file_path}")
    time = data[:, 0] * CAL_TIME_FACTOR
    if np.any(np.diff(time) <= 0):
        raise ValueError(f"标定时间必须严格递增：{file_path}")
    return time, data[:, 1]


def calculate_calibration(file_path, name):
    """有效标定电压 = 稳定平台平均值 - 基线平均值。"""
    time, voltage = read_calibration_data(file_path)
    time_us = time * 1e6
    tol = 1e-8  # 避免浮点误差遗漏区间端点
    b = ((time_us >= CAL_BASELINE_US[0] - tol)
         & (time_us <= CAL_BASELINE_US[1] + tol))
    p = ((time_us >= CAL_PLATEAU_US[0] - tol)
         & (time_us <= CAL_PLATEAU_US[1] + tol))
    if CAL_BASELINE_US[1] >= CAL_PLATEAU_US[0]:
        raise ValueError("标定基线和平台区间不能重叠。")
    if min(np.count_nonzero(b), np.count_nonzero(p)) < 2:
        raise ValueError(f"{name}标定区间内数据不足：{file_path}")
    baseline = np.mean(voltage[b])
    plateau = np.mean(voltage[p])
    u0 = plateau - baseline
    if u0 <= 0:
        raise ValueError(f"{name}有效标定电压非正，请检查极性及区间。")
    print(f"\n========== {name}电路标定 ==========")
    print(f"文件：{file_path}")
    print(f"基线电压：{baseline:.9f} V")
    print(f"平台电压：{plateau:.9f} V")
    print(f"有效标定电压：{u0:.9f} V")
    print(f"平台标准差：{np.std(voltage[p], ddof=1):.9f} V")
    return time_us, voltage - baseline, u0


def plot_calibration_voltage():
    # BD1对应入射杆（入射波、反射波），BD2对应透射杆。
    t1, cal1, u0_i = calculate_calibration(BD1_FILE, "BD1")
    t2, cal2, u0_t = calculate_calibration(BD2_FILE, "BD2")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t1, cal1, color="black", linewidth=1.3,
            label=f"BD1: Incident bar ({u0_i:.6f} V)")
    ax.plot(t2, cal2, color="red", linewidth=1.3,
            label=f"BD2: Transmission bar ({u0_t:.6f} V)")
    ax.axvspan(*CAL_BASELINE_US, color="gray", alpha=0.12,
               label="Baseline window")
    ax.axvspan(*CAL_PLATEAU_US, color="blue", alpha=0.08,
               label="Plateau window")
    ax.axhline(u0_i, color="black", linestyle=":", linewidth=0.8)
    ax.axhline(u0_t, color="red", linestyle=":", linewidth=0.8)
    ax.set_xlim(CAL_BASELINE_US[0], CAL_PLATEAU_US[1] + 20)
    ax.set_xlabel(r"Time ($\mu$s)")
    ax.set_ylabel("Baseline-corrected calibration voltage (V)")
    ax.legend()
    save_figure(fig, "03_calibration_voltage.png")
    return u0_i, u0_t


# ==================================================
# 二十二、图4：工程应变速率-时间曲线
# ==================================================

def plot_strain_rate(
    time,
    strain_rate,
    ref_time,
    ref_rate,
    ref_label
):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        time * 1e6,
        strain_rate,
        color="black",
        linewidth=1.5,
        label="Two-wave method"
    )

    ax.plot(
        ref_time * 1e6,
        ref_rate,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=ref_label
    )

    ax.axhline(
        0,
        color="gray",
        linestyle=":",
        linewidth=0.8
    )

    ax.axvline(
        EFFECTIVE_DURATION_US,
        color="gray",
        linestyle=":",
        label="Selected loading end"
    )

    ax.set_xlabel(r"Time ($\mu$s)")

    ax.set_ylabel(
        r"Engineering strain rate (s$^{-1}$)"
    )

    ax.legend()

    save_figure(fig, "04_strainrate_time.png")


# ==================================================
# 二十三、图5：工程应力-应变曲线
# ==================================================

def plot_stress_strain(
    strain,
    stress,
    ref_strain,
    ref_stress,
    ref_label
):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        strain,
        stress,
        color="black",
        linewidth=1.5,
        label="Two-wave method"
    )

    ax.plot(
        ref_strain,
        ref_stress,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=ref_label
    )

    ax.set_xlabel("Engineering strain")

    ax.set_ylabel("Engineering stress (MPa)")

    ax.legend()

    save_figure(fig, "05_stress_strain.png")


# ==================================================
# 二十四、图6：动态应力平衡检验
# ==================================================

def plot_force_balance(
    time,
    strain_I,
    strain_R,
    strain_T
):
    """
    入射端作用力：
        F_I = E_B * A_I * (strain_I + strain_R)

    透射端作用力：
        F_T = E_B * A_T * strain_T

    此处使用入射波仅用于动态应力平衡检验。
    """

    # 入射端力，N
    force_I = (
        E_B * A_I
        * (strain_I + strain_R)
    )

    # 透射端力，N
    force_T = (
        E_B * A_T * strain_T
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        time * 1e6,
        force_I / 1000.0,
        color="black",
        linewidth=1.5,
        label="Incident-side force"
    )

    ax.plot(
        time * 1e6,
        force_T / 1000.0,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Transmission-side force"
    )

    ax.axvline(
        EFFECTIVE_DURATION_US,
        color="gray",
        linestyle=":",
        label="Selected loading end"
    )

    ax.set_xlabel(r"Time ($\mu$s)")

    ax.set_ylabel("Force (kN)")

    ax.legend()

    save_figure(fig, "06_force_balance.png")

    # ----------------------------------------------
    # 动态应力平衡定量分析
    # ----------------------------------------------

    average_force = (
        np.abs(force_I)
        + np.abs(force_T)
    ) / 2.0

    effective_mask = (
        time <= EFFECTIVE_DURATION_US * 1e-6
        + 1e-12
    )

    peak_force = np.max(
        average_force[effective_mask]
    )

    # 排除低载荷区域
    mask = (
        effective_mask
        & (average_force > 0.10 * peak_force)
    )

    if np.any(mask):

        relative_error = (
            np.abs(
                force_I[mask] - force_T[mask]
            )
            / average_force[mask]
        )

        balanced_fraction = np.mean(
            relative_error <= BALANCE_TOLERANCE
        )

        print("\n========== 动态应力平衡 ==========")

        print(
            f"平均相对力差："
            f"{np.mean(relative_error) * 100:.2f}%"
        )

        print(
            f"最大相对力差："
            f"{np.max(relative_error) * 100:.2f}%"
        )

        print(
            f"相对力差不超过"
            f"{BALANCE_TOLERANCE * 100:.1f}%的"
            f"数据点比例："
            f"{balanced_fraction * 100:.2f}%"
        )

        print(
            "注意：以上仅为诊断指标，"
            "程序不会自动删除不平衡的数据。"
        )

    else:

        print(
            "警告：没有足够的有效载荷数据"
            "用于动态应力平衡分析。"
        )


# ==================================================
# 二十五、输出双波法DAT数据
# ==================================================

def save_dat(
    time,
    strain_rate,
    strain,
    stress
):

    status = (
        "confirmed"
        if PARAMETERS_CONFIRMED
        else "provisional"
    )

    # ----------------------------------------------
    # 工程应变速率-时间
    # ----------------------------------------------

    rate_data = np.column_stack(
        (time, strain_rate)
    )

    rate_path = os.path.join(
        OUT_DIR,
        "strainrate_time.dat"
    )

    np.savetxt(
        rate_path,
        rate_data,
        fmt="%.10e",
        delimiter="\t",
        header=(
            f"Status: {status}\n"
            "Method: Two-wave method\n"
            f"L0(mm): {L0 * 1e3:.6f}\n"
            "Time(s)\tEngineering_strain_rate(1/s)"
        )
    )

    # ----------------------------------------------
    # 工程应力-应变
    # ----------------------------------------------

    stress_data = np.column_stack(
        (strain, stress)
    )

    stress_path = os.path.join(
        OUT_DIR,
        "eng_stress_strain.dat"
    )

    np.savetxt(
        stress_path,
        stress_data,
        fmt="%.10e",
        delimiter="\t",
        header=(
            f"Status: {status}\n"
            "Method: Two-wave method\n"
            f"L0(mm): {L0 * 1e3:.6f}\n"
            f"Area(mm^2): {A_S * 1e6:.6f}\n"
            "Engineering_strain\t"
            "Engineering_stress(MPa)"
        )
    )

    print("\n========== DAT数据输出 ==========")

    print(rate_path)

    print(stress_path)


# ==================================================
# 二十六、输出实验参数
# ==================================================

def print_parameters():

    print("\n========== 实际实验参数 ==========")

    print(f"压杆波速：{C_B:.2f} m/s")

    print(
        f"压杆弹性模量："
        f"{E_B / 1e9:.2f} GPa"
    )

    print(
        f"入射杆直径："
        f"{D_I * 1e3:.4f} mm"
    )

    print(
        f"透射杆直径："
        f"{D_T * 1e3:.4f} mm"
    )

    print(
        f"入射杆截面积："
        f"{A_I * 1e6:.6f} mm²"
    )

    print(
        f"透射杆截面积："
        f"{A_T * 1e6:.6f} mm²"
    )

    print(
        f"试样实际长度："
        f"{L0 * 1e3:.4f} mm"
    )

    print(
        f"试样实际宽度："
        f"{WIDTH * 1e3:.4f} mm"
    )

    print(
        f"试样实际高度："
        f"{HEIGHT * 1e3:.4f} mm"
    )

    print(
        f"试样实际截面积："
        f"{A_S * 1e6:.6f} mm²"
    )

    print("\n========== D-Wave等效参数 ==========")

    print(
        f"D0 = {D_EQ * 1e3:.6f} mm"
    )

    print(
        f"L0 = {L0 * 1e3:.6f} mm"
    )

    print(
        f"等效圆柱截面积："
        f"{np.pi * D_EQ**2 / 4 * 1e6:.6f} mm²"
    )


# ==================================================
# 二十七、主程序
# ==================================================

def plot_extra_diagnostics(time, stress, strain_I, strain_R, strain_T,
                           ref_time, ref_rate, ref_strain, ref_stress, ref_label):
    # 参考应力时间由参考应变率积分反算；不外推，不跨越应变回退。
    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(time*1e6, stress, 'k-', label="Two-wave method")
    if np.all(np.diff(ref_time)>0) and np.all(np.diff(ref_strain)>0):
        ref_eps = calculate_strain(ref_time, ref_rate)
        valid = (ref_eps >= ref_strain[0]) & (ref_eps <= ref_strain[-1])
        if np.any(valid):
            ax.plot(ref_time[valid]*1e6,
                    np.interp(ref_eps[valid],ref_strain,ref_stress), 'r--',
                    label=ref_label+" (reconstructed)")
    else:
        print("警告：参考时间或应变非严格递增，跳过参考应力时间反算")
    ax.axvline(EFFECTIVE_DURATION_US,color='gray',linestyle=':')
    ax.set(xlabel=r"Time ($\mu$s)",ylabel="Engineering stress (MPa)")
    ax.legend(); save_figure(fig,"07_stress_time.png")
    fi = E_B*A_I*(strain_I+strain_R)
    ft = E_B*A_T*strain_T
    avg = (np.abs(fi)+np.abs(ft))/2
    loading = time <= EFFECTIVE_DURATION_US*1e-6+1e-12
    valid = (avg > 0.1*np.max(avg[loading])) & (avg>0)
    error = np.full_like(avg,np.nan)
    error[valid] = 100*np.abs(fi[valid]-ft[valid])/avg[valid]
    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(time*1e6,error,'k-',label="Force imbalance")
    for level in (5,10):
        ax.axhline(level,linestyle='--',label=f"{level}%")
    ax.axvline(EFFECTIVE_DURATION_US,color='gray',linestyle=':')
    ax.set(xlabel=r"Time ($\mu$s)",ylabel="Relative force difference (%)")
    ax.legend(); save_figure(fig,"08_force_balance_error.png")
    np.savetxt(os.path.join(OUT_DIR,"diagnostics_time.dat"),
               np.column_stack((time,stress,fi,ft,error)),
               header="Time(s) Stress(MPa) Incident_force(N) Transmitted_force(N) Imbalance(%)")


def main():

    print("\n========== SHPB数据处理 ==========")

    print("计算方法：反射波和透射波双波法")

    print(f"三波起点识别方式：{START_MODE}")

    if not PARAMETERS_CONFIRMED:

        print(
            "警告：标定参数、移波起点及有效加载"
            "区间尚未全部确认，当前结果为试算。"
        )

    print_parameters()

    # ----------------------------------------------
    # 1. 读取原始TXT数据
    # ----------------------------------------------

    t1, ch1, t2, ch2 = read_raw_data(
        RAW_FILE
    )

    dt = np.median(np.diff(t1))

    dt2 = np.median(np.diff(t2))

    if not np.allclose(
        np.diff(t1),
        dt,
        rtol=1e-4,
        atol=1e-12
    ):

        raise ValueError("CH1采样间隔不均匀。")

    if not np.allclose(
        np.diff(t2),
        dt2,
        rtol=1e-4,
        atol=1e-12
    ):

        raise ValueError("CH2采样间隔不均匀。")

    if not np.isclose(
        dt,
        dt2,
        rtol=1e-4,
        atol=1e-12
    ):

        raise ValueError("两个通道采样间隔不同。")

    print("\n========== 原始数据 ==========")

    print(f"CH1数据点数：{len(ch1)}")

    print(f"CH2数据点数：{len(ch2)}")

    print(
        f"采样间隔："
        f"{dt * 1e6:.6f} μs"
    )

    print(
        f"采样频率："
        f"{1.0 / dt:.6e} Hz"
    )

    # ----------------------------------------------
    # 2. 基线校正
    # ----------------------------------------------

    baseline1, noise1, ch1_corrected = (
        calculate_baseline(ch1)
    )

    baseline2, noise2, ch2_corrected = (
        calculate_baseline(ch2)
    )

    print("\n========== 基线电压 ==========")

    print(f"CH1基线：{baseline1:.10f} V")

    print(f"CH2基线：{baseline2:.10f} V")

    print(f"CH1噪声标准差：{noise1:.10f} V")

    print(f"CH2噪声标准差：{noise2:.10f} V")

    # ----------------------------------------------
    # 3. 确定入射波起点
    # ----------------------------------------------

    if START_MODE == "manual":

        t_I = MANUAL_T_I_US * 1e-6

    else:

        t_I = find_wave_start(
            time=t1,
            voltage=ch1,
            baseline=baseline1,
            noise_std=noise1,
            search_us=INCIDENT_SEARCH_US,
            polarity=1,
            wave_name="入射波",
            use_word_method=True,
            peak_ratio=INCIDENT_PEAK_RATIO, fit_points=INCIDENT_FIT_POINTS
        )

    if t1[BASELINE_POINTS - 1] >= t_I:

        raise ValueError(
            "前100个数据点可能包含入射波。"
        )

    # ----------------------------------------------
    # 4. 理论传播时间
    # ----------------------------------------------

    t_R_theory, t_T_theory = (
        calculate_theoretical_start(t_I)
    )

    print("\n========== 理论传播时间 ==========")

    print(
        f"理论反射波起点："
        f"{t_R_theory * 1e6:.4f} μs"
    )

    print(
        f"理论透射波起点："
        f"{t_T_theory * 1e6:.4f} μs"
    )

    # ----------------------------------------------
    # 5. 确定实际反射波和透射波起点
    # ----------------------------------------------

    if START_MODE == "auto":

        t_R = find_wave_start(
            time=t1,
            voltage=ch1,
            baseline=baseline1,
            noise_std=noise1,
            search_us=REFLECTED_SEARCH_US,
            polarity=-1,
            wave_name="反射波",
            peak_ratio=REFLECTED_PEAK_RATIO, fit_points=REFLECTED_FIT_POINTS
        )

        t_T = find_wave_start(
            time=t2,
            voltage=ch2,
            baseline=baseline2,
            noise_std=noise2,
            search_us=TRANSMITTED_SEARCH_US,
            polarity=1,
            wave_name="透射波",
            peak_ratio=TRANSMITTED_PEAK_RATIO, fit_points=TRANSMITTED_FIT_POINTS
        )

    elif START_MODE == "theory":

        t_R = t_R_theory

        t_T = t_T_theory

    elif START_MODE == "manual":

        t_R = MANUAL_T_R_US * 1e-6

        t_T = MANUAL_T_T_US * 1e-6

    else:

        raise ValueError(
            "START_MODE必须为"
            "'auto'、'theory'或'manual'。"
        )

    if not (
        t1[0] <= t_I <= t1[-1]
        and t1[0] <= t_R <= t1[-1]
        and t2[0] <= t_T <= t2[-1]
    ):

        raise ValueError("三波起点超出数据范围。")

    if t_R <= t_I or t_T <= t_I:

        raise ValueError("三波起点顺序异常。")

    if t2[BASELINE_POINTS - 1] >= t_T:

        raise ValueError(
            "CH2基线区间可能包含透射波。"
        )

    print("\n========== 三波起点对比 ==========")

    print(f"入射波：{t_I * 1e6:.4f} μs")

    print(f"反射波：{t_R * 1e6:.4f} μs")

    print(f"透射波：{t_T * 1e6:.4f} μs")

    print(
        f"反射波与理论值偏差："
        f"{(t_R - t_R_theory) * 1e6:.4f} μs"
    )

    print(
        f"透射波与理论值偏差："
        f"{(t_T - t_T_theory) * 1e6:.4f} μs"
    )

    # ----------------------------------------------
    # 6. 三波离散移波
    # ----------------------------------------------

    (
        time,
        voltage_I,
        voltage_R,
        voltage_T,
        actual_t_I,
        actual_t_R,
        actual_t_T
    ) = align_waves(
        t1,
        ch1_corrected,
        t2,
        ch2_corrected,
        t_I,
        t_R,
        t_T,
        dt
    )

    # ----------------------------------------------
    # 7. 图1：原始波形
    # ----------------------------------------------

    plot_raw_wave(
        t1,
        ch1,
        t2,
        ch2,
        actual_t_I,
        actual_t_R,
        actual_t_T
    )

    # ----------------------------------------------
    # 8. 图2：移波后的三波
    # ----------------------------------------------

    plot_aligned_waves(
        time,
        voltage_I,
        voltage_R,
        voltage_T
    )

    # ----------------------------------------------
    # 9. 图3：电路标定
    # ----------------------------------------------

    u0_i, u0_t = plot_calibration_voltage()

    u0_r = u0_i  # 入射波和反射波共用BD1标定电压

    # ----------------------------------------------
    # 10. 电压转换为压杆应变
    # ----------------------------------------------

    strain_I, strain_R, strain_T = (
        voltage_to_strain(
            voltage_I,
            voltage_R,
            voltage_T,
            u0_i,
            u0_r,
            u0_t
        )
    )

    # ----------------------------------------------
    # 11. 双波法计算
    # ----------------------------------------------

    strain_rate, strain, stress = (
        calculate_two_wave(
            time,
            strain_R,
            strain_T
        )
    )

    # ----------------------------------------------
    # 12. 选择有效加载区间
    # ----------------------------------------------

    mask = (
        time <= EFFECTIVE_DURATION_US * 1e-6
        + 1e-12
    )

    if np.count_nonzero(mask) < 2:

        raise ValueError("有效加载数据点不足。")

    if time[-1] < EFFECTIVE_DURATION_US * 1e-6 - 1e-12:

        print(
            "警告：原始波形不足指定的"
            "有效加载时长。"
        )

    effective_time = time[mask]

    effective_rate = strain_rate[mask]

    effective_strain = strain[mask]

    effective_stress = stress[mask]

    # ----------------------------------------------
    # 13. 读取D-Wave参考数据
    # ----------------------------------------------

    ref_strain, ref_stress = read_reference_data(
        REF_STRESS_FILE
    )

    ref_time, ref_rate = read_reference_data(
        REF_RATE_FILE
    )

    ref_strain *= REF_STRAIN_FACTOR

    ref_stress *= REF_STRESS_FACTOR

    ref_time *= REF_TIME_FACTOR

    ref_rate *= REF_RATE_FACTOR

    if REF_TIME_ZERO:

        ref_time = ref_time - ref_time[0]

    ref_label = "D-Wave"

    # ----------------------------------------------
    # 14. 可选：修正旧D-Wave数据的几何参数
    # ----------------------------------------------

    if CORRECT_REF_GEOMETRY:

        original_area = (
            np.pi
            * (REF_ORIGINAL_D0_MM * 1e-3)**2
            / 4.0
        )

        original_length = (
            REF_ORIGINAL_L0_MM * 1e-3
        )

        if original_area <= 0 or original_length <= 0:

            raise ValueError(
                "原始D-Wave几何参数必须大于0。"
            )

        stress_factor = original_area / A_S

        strain_factor = original_length / L0

        ref_stress *= stress_factor

        ref_strain *= strain_factor

        ref_rate *= strain_factor

        ref_label = "D-Wave (geometry corrected)"

        print("\n========== D-Wave几何修正 ==========")

        print(
            f"原始试样截面积："
            f"{original_area * 1e6:.6f} mm²"
        )

        print(
            f"实际试样截面积："
            f"{A_S * 1e6:.6f} mm²"
        )

        print(
            f"应力修正系数："
            f"{stress_factor:.8f}"
        )

        print(
            f"应变及应变速率修正系数："
            f"{strain_factor:.8f}"
        )

    else:

        print(
            "\n注意：未对D-Wave参考数据进行"
            "几何参数修正。"
        )

        print(
            "请确认参考DAT文件已经按照"
            "实际试样尺寸重新导出。"
        )

    # ----------------------------------------------
    # 15. 图4：工程应变速率-时间曲线
    # ----------------------------------------------

    plot_strain_rate(
        time,
        strain_rate,
        ref_time,
        ref_rate,
        ref_label
    )

    # ----------------------------------------------
    # 16. 图5：工程应力-应变曲线
    # ----------------------------------------------

    plot_stress_strain(
        effective_strain,
        effective_stress,
        ref_strain,
        ref_stress,
        ref_label
    )

    # ----------------------------------------------
    # 17. 图6：动态应力平衡
    # ----------------------------------------------

    plot_force_balance(
        time,
        strain_I,
        strain_R,
        strain_T
    )

    # ----------------------------------------------
    # 18. 输出双波法DAT数据
    # ----------------------------------------------

    plot_extra_diagnostics(time, stress, strain_I, strain_R, strain_T,
                           ref_time, ref_rate, ref_strain, ref_stress, ref_label)

    save_dat(
        effective_time,
        effective_rate,
        effective_strain,
        effective_stress
    )

    # ----------------------------------------------
    # 19. 输出电路标定参数
    # ----------------------------------------------

    print("\n========== 电路标定参数 ==========")

    print(f"入射波标定电压：{u0_i:.6f} V")

    print(f"反射波标定电压：{u0_r:.6f} V")

    print(f"透射波标定电压：{u0_t:.6f} V")

    print(
        f"入射杆标定电阻变化量："
        f"{DELTA_R1:.8f} Ω"
    )

    print(
        f"透射杆标定电阻变化量："
        f"{DELTA_R2:.8f} Ω"
    )

    # ----------------------------------------------
    # 20. 输出双波法计算结果
    # ----------------------------------------------

    duration = effective_time[-1]

    average_rate = (
        effective_strain[-1] / duration
    )

    print("\n========== 双波法计算结果 ==========")

    print(
        f"有效加载时间："
        f"{duration * 1e6:.4f} μs"
    )

    print(
        f"最大工程应变速率："
        f"{np.max(effective_rate):.4f} s^-1"
    )

    print(
        f"平均工程应变速率："
        f"{average_rate:.4f} s^-1"
    )

    print(
        f"最大工程应变："
        f"{np.max(effective_strain):.8f}"
    )

    print(
        f"最大工程应变百分比："
        f"{np.max(effective_strain) * 100:.4f}%"
    )

    print(
        f"最大工程应力："
        f"{np.max(effective_stress):.4f} MPa"
    )

    # ----------------------------------------------
    # 21. 检查应变回退
    # ----------------------------------------------

    if np.any(
        np.diff(effective_strain) < 0
    ):

        print(
            "\n警告：双波法有效加载区间内"
            "存在应变回退，请检查反射波及卸载过程。"
        )

    print("\n全部数据处理完成！")

    print(f"输出目录：{OUT_DIR}")

    if SHOW_FIGURES:

        plt.show()


# ==================================================
# 二十八、程序入口
# ==================================================

if __name__ == "__main__":

    main()
