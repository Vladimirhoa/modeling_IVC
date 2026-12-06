import matplotlib.pyplot as plt
import numpy as np

SIS_Ipump = []
FFO_V = []
with open("sis_ipump_10t_05b.txt", "r", encoding="utf-8") as f:
    for line in f:
        V, I = map(float, line.split())

        SIS_Ipump.append(I * 10 ** 6)
        FFO_V.append(V * 10 ** 3)
plt.plot(FFO_V, SIS_Ipump)

plt.xlabel("FFO Voltage (mV)")       # подпись оси X
plt.ylabel("SIS Pump Current ($\mu$A)")  # подпись оси Y
plt.title("SIS voltage 2.5 mV")     # заголовок графика
plt.grid(True)
plt.savefig("sis_ipump_10t_05b.png")