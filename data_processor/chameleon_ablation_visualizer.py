import numpy as np
import matplotlib.pyplot as plt

data = np.array([
    [5850186, 0.9882621, 36.9392014, 0.0117483],
    [732087,  0.9877145, 36.757225,  0.0127502],
    [216452,  0.9860457, 36.354908,  0.0143418],
    [91455,   0.9832284, 35.7235374, 0.0196296],
    [47023,   0.980161,  35.0846443, 0.0232961],
    [27098,   0.9766629, 34.4260216, 0.0281721],
    [17137,   0.9732582, 33.8415108, 0.0328715],
    [11439,   0.9697406, 33.2882156, 0.0378041],
    [7997,    0.9657237, 32.6947021, 0.0439676],
    [5867,    0.9620491, 32.2144165, 0.0496472],
])

gs = data[:, 0]  # Gaussian count, left untouched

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

