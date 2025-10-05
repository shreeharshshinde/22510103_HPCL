import sys
import pandas as pd
import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    print("Usage: python3 plot_performance.py perf.csv")
    sys.exit(1)

df = pd.read_csv(sys.argv[1])

# Compute speedup = seq_time / time
df['speedup'] = df['seq_time'] / df['time']

# -------- Plot 1: Speedup vs Threads --------
plt.figure(figsize=(6,4))
for prob in df['problem'].unique():
    sub = df[df['problem'] == prob].sort_values('threads')
    plt.plot(sub['threads'], sub['speedup'], marker='o', label=prob)

plt.xlabel('Threads')
plt.ylabel('Speedup (Tseq / Tp)')
plt.title('Parallel Speedup')
plt.grid(True)
plt.legend()
plt.savefig('speedup.png', dpi=150)
plt.show()

# -------- Plot 2: Wasted computation (only for rows that have it) --------
spec_df = df.dropna(subset=['wasted_percent'])
if not spec_df.empty:
    plt.figure(figsize=(6,4))
    sub = spec_df.sort_values('threads')
    plt.plot(sub['threads'], sub['wasted_percent'], marker='s', color='red')
    plt.xlabel('Threads')
    plt.ylabel('Wasted Computation (%)')
    plt.title('Speculative Decomposition Wasted Work')
    plt.grid(True)
    plt.savefig('wasted.png', dpi=150)
    plt.show()
else:
    print("No wasted_percent data found, skipping wasted computation plot.")
