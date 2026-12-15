"""Plot one sensor around the first freezing episode.
Usage: python plot_freeze.py ankleR_acc_x
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt

channel = sys.argv[1] if len(sys.argv) > 1 else "ankleR_acc_x"
df = pd.read_csv("data/sensor_data.csv", sep=None, engine="python")
df.columns = df.columns.str.strip()

i = df.index[(df.fog == 1) & (df.fog.shift() == 0)][0]      # first freeze starts here
part = df.iloc[max(i - 600, 0): i + 600]                    # 10 s either side
part = part[(part.subjectID == df.subjectID[i]) & (part.taskID == df.taskID[i])]

t = (part.index - i) / 60
y = part[channel]
plt.figure(figsize=(14, 4))
plt.plot(t, y)
plt.fill_between(t, y.min(), y.max(), where=(part.fog == 1).values, color="red", alpha=0.2)
plt.xlabel("seconds from freeze start")
plt.ylabel(channel)
plt.title(f"{channel}: expert-labelled freeze in red (one patient, one episode)")
plt.tight_layout()
plt.savefig(f"results/freeze_{channel}.png", dpi=150)
plt.show()
