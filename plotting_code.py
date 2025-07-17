import matplotlib.pyplot as plt

# Define scales and function labels
scales = [2, 4, 6, 8]
functions = [
    "sin(2π2x)sin(2π2y)",
    "sin(2π3x)sin(2π3y)",
    "sin(2π4x)sin(2π4y)",
    "sin(2π5x)sin(2π5y)",
    "sin(2π6x)sin(2π6y)",
    "Superposition sin(4πx)sin(4πy) + sin(12πx)sin(12πy)"
]

# Bicubic L1 losses
bicubic_l1 = {
    "sin(2π2x)sin(2π2y)": [0.012250, 0.010371, 0.010233, 0.010207],
    "sin(2π3x)sin(2π3y)": [0.016976, 0.015149, 0.015254, 0.015343],
    "sin(2π4x)sin(2π4y)": [0.020541, 0.018720, 0.019138, 0.019417],
    "sin(2π5x)sin(2π5y)": [0.024444, 0.019283, 0.020362, 0.020891],
    "sin(2π6x)sin(2π6y)": [0.033411, 0.016961, 0.017937, 0.018643],
    "Superposition sin(4πx)sin(4πy) + sin(12πx)sin(12πy)": [0.017664, 0.009802, 0.010181, 0.010482]
}

# Thera L1 losses
thera_l1 = {
    "sin(2π2x)sin(2π2y)": [0.000584, 0.000244, 0.000198, 0.000199],
    "sin(2π3x)sin(2π3y)": [0.002743, 0.000473, 0.000320, 0.000300],
    "sin(2π4x)sin(2π4y)": [0.007121, 0.001006, 0.000491, 0.000383],
    "sin(2π5x)sin(2π5y)": [0.014130, 0.002050, 0.000887, 0.000738],
    "sin(2π6x)sin(2π6y)": [0.023752, 0.003906, 0.001315, 0.000917],
    "Superposition sin(4πx)sin(4πy) + sin(12πx)sin(12πy)": [0.028163, 0.017817, 0.016170, 0.015699]
}

# -------- LOG-LOG PLOTS --------
plt.figure()
for func in functions:
    plt.plot(scales, bicubic_l1[func], marker='o', label=func)
plt.title("Bicubic L1 Loss vs Scale (Log-Log)")
plt.xlabel("Scale (log)")
plt.ylabel("L1 Loss (log)")
plt.xscale("log")
plt.yscale("log")
plt.legend()
plt.grid(True, which='both', linestyle='--')
plt.tight_layout()

plt.figure()
for func in functions:
    plt.plot(scales, thera_l1[func], marker='o', label=func)
plt.title("Thera L1 Loss vs Scale (Log-Log)")
plt.xlabel("Scale (log)")
plt.ylabel("L1 Loss (log)")
plt.xscale("log")
plt.yscale("log")
plt.legend()
plt.grid(True, which='both', linestyle='--')
plt.tight_layout()

# -------- IMPROVEMENT RATIO BAR PLOTS --------
# Calculate improvement ratios
improvements_step1 = {func: thera_l1[func][0] / thera_l1[func][1] for func in functions}  # 2x / 4x
improvements_step2 = {func: thera_l1[func][1] / thera_l1[func][3] for func in functions}  # 4x / 8x

# Plot 2x → 4x improvement
plt.figure()
plt.bar(improvements_step1.keys(), improvements_step1.values())
plt.title("Thera Improvement Ratio: L1(2x) / L1(4x)")
plt.ylabel("Improvement Ratio")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Plot 4x → 8x improvement
plt.figure()
plt.bar(improvements_step2.keys(), improvements_step2.values())
plt.title("Thera Improvement Ratio: L1(4x) / L1(8x)")
plt.ylabel("Improvement Ratio")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

plt.show()
