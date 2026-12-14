import numpy as np
import matplotlib.pyplot as plt
import sys

input_file = '../output/miranda_downsampled_ablation/results.csv'

with open(input_file, 'r') as csv_file:
    data = np.loadtxt(csv_file, delimiter=',', skiprows=1)

print()

sys.exit(0)

def minmax(x):
    return (x - x.min()) / (x.max() - x.min())

plt.figure(figsize=(30, 10))
plt.plot(gs, minmax(data[:, 1]), 'o-', label='SSIM')
plt.plot(gs, minmax(data[:, 2]), 's-', label='PSNR')
plt.plot(gs, minmax(data[:, 3]), '^-', label='LPIPS')

plt.xlim(0, gs.max() * 1.02)  # linear axis from 0 to max (small margin so the last point isn't clipped)
plt.xticks(gs, [f'{int(v):,}' for v in gs], rotation=90)  # a tick at every data point's x value
plt.xlabel('Gaussian count')
plt.ylabel('Normalized value (min-max)')
plt.title('Metrics vs. Gaussian count')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('../output/chameleon_ablation_gs_count_ssim.png', dpi=300)

