#!/usr/bin/env python
# coding: utf-8

# # Enhancement training (IMNet_end2end_3 + EnhanceUNet)
# 
# **Data:** `output/ablation/fsgs_ablation` — `meta.json` lists 15613 pairs: 1201 GT views x 13 ablation configs (`c00`..`c12`),
# each pair = `rendered/XXXXX_cYY.png` (input) and `gt/XXXXX.png` (target), all 256x256.
# Train/test split is **by view** (3DGS convention: every `LLFFHOLD`-th view is test), so test views are never seen in training under any config.
# 
# The model outputs `pr_full` (decoder reconstruction) and `predict` (enhanced image), both **bx3x256x256** in [-1, 1].
# 
# **Loss (same as 3DGS):** `L = (1 - λ) * L1 + λ * (1 - SSIM)` with `λ = 0.2`, computed on images mapped to [0, 1].
# It is applied to both `pr_full` (vs. input) and `predict` (vs. ground truth).

# In[1]:


import sys, os, copy, time, json
sys.path.insert(0, os.path.abspath('..'))  # repo root, for utils.loss_utils

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import numpy as np

import models
from utils.loss_utils import l1_loss, ssim

import matplotlib
matplotlib.use('Agg')  # headless: save plots to files


# In[2]:


LAMBDA_DSSIM = 0.2  # same as 3DGS (arguments/__init__.py: lambda_dssim)

def to01(x):
    # [-1, 1] -> [0, 1]
    return (x + 1.0) * 0.5

def photometric_loss(pred, gt, lambda_dssim=LAMBDA_DSSIM):
    """3DGS photometric loss: (1 - λ) * L1 + λ * (1 - SSIM). Inputs in [-1, 1]."""
    pred, gt = to01(pred), to01(gt)
    return (1.0 - lambda_dssim) * l1_loss(pred, gt) + lambda_dssim * (1.0 - ssim(pred, gt))

def psnr(pred, gt):
    """Per-image PSNR in dB. Inputs in [-1, 1], shape bx3xHxW."""
    mse = ((to01(pred) - to01(gt)) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-10))


# In[3]:


IMG_RES = 256
DATA_ROOT = os.path.abspath('../output/ablation/fsgs_ablation')
LLFFHOLD = 8  # every 8th GT view -> test set

from torchvision.io import read_image, ImageReadMode
import torchvision.transforms.functional as TF

def load_rgb_uint8(path):
    img = read_image(path, mode=ImageReadMode.RGB)  # 3xHxW uint8
    if img.shape[-2:] != (IMG_RES, IMG_RES):
        img = TF.resize(img, [IMG_RES, IMG_RES], antialias=True)
    return img

class FSGSAblationDataset(Dataset):
    """(rendered, gt) pairs from meta.json. Stored as uint8 to save RAM (~3 GB for everything);
    converted to float in [-1, 1] on access. Each GT image is loaded once and shared by its 13 renders."""
    def __init__(self, root, split, llffhold=LLFFHOLD, configs=None, max_pairs=None, seed=0):
        meta = json.load(open(os.path.join(root, 'meta.json')))
        view_id = lambda e: int(os.path.splitext(os.path.basename(e['gt']))[0])
        is_test = lambda e: view_id(e) % llffhold == 0
        meta = [e for e in meta if is_test(e) == (split == 'test')]
        if configs is not None:
            meta = [e for e in meta if e['config_id'] in configs]
        if max_pairs is not None and len(meta) > max_pairs:
            import random
            meta = random.Random(seed).sample(meta, max_pairs)  # fixed seed -> reproducible subset
        self.meta = meta
        self.names = [os.path.splitext(os.path.basename(e['rendered']))[0] for e in meta]

        gt_paths = sorted({e['gt'] for e in meta})
        gt_index = {p: i for i, p in enumerate(gt_paths)}
        self.gt = torch.empty((len(gt_paths), 3, IMG_RES, IMG_RES), dtype=torch.uint8)
        for i, p in enumerate(tqdm(gt_paths, desc=f'{split} gt')):
            self.gt[i] = load_rgb_uint8(os.path.join(root, p))

        self.x = torch.empty((len(meta), 3, IMG_RES, IMG_RES), dtype=torch.uint8)
        self.gt_idx = torch.empty(len(meta), dtype=torch.long)
        for i, e in enumerate(tqdm(meta, desc=f'{split} rendered')):
            self.x[i] = load_rgb_uint8(os.path.join(root, e['rendered']))
            self.gt_idx[i] = gt_index[e['gt']]
        print(f"{split}: {len(meta)} pairs, {len(gt_paths)} views")

    @staticmethod
    def to_float(t):
        return t.float() / 127.5 - 1.0  # uint8 -> [-1, 1]

    def __getitem__(self, index):
        return self.to_float(self.x[index]), self.to_float(self.gt[self.gt_idx[index]])

    def __len__(self):
        return len(self.meta)


# In[4]:


NUM_TRAIN_PAIRS = 5000  # random subset of the 13650 training pairs (None = use all)
train_dataset = FSGSAblationDataset(DATA_ROOT, 'train', max_pairs=NUM_TRAIN_PAIRS)
test_dataset  = FSGSAblationDataset(DATA_ROOT, 'test')

train_dataloader = DataLoader(train_dataset, batch_size=28, shuffle=True, num_workers=0, pin_memory=True)
test_dataloader  = DataLoader(test_dataset, batch_size=64, pin_memory=True)


# In[5]:


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("on:", device)


# In[6]:


torch.manual_seed(42)
pattern = torch.rand(256, 256).reshape(1, 1, 256, 256).to(device)

mean_value = 0.1
min_value = 0

model = models.IMNet_end2end_3(pattern, mean_value, min_value).to(device)

learning_rate = 2e-4
rnn_learning_rate = 5e-5  # lower LR for the enhancement branch (it starts as identity)
rnn_params = list(model.rnn.parameters())
rnn_ids = {id(p) for p in rnn_params}
other_params = [p for p in model.parameters() if id(p) not in rnn_ids]
optimizer = torch.optim.Adam([
    {'params': other_params, 'lr': learning_rate},
    {'params': rnn_params, 'lr': rnn_learning_rate},
])

# weights of the two loss terms
W_PR_FULL = 0.5   # pr_full vs input
W_PREDICT = 0.5   # predict vs ground truth

print("total number of parameters: ", sum(p.numel() for p in model.parameters()))


# ## Train

# In[7]:


num_epochs = 100
early_stop_patience = 10

train_loss_list, test_loss_list, test_psnr_list = [], [], []
best_test_loss = float('inf')
best_model, best_epoch = None, 0
epochs_no_improve = 0

def compute_loss(inputs, targets):
    pr_full, predicted = model(inputs)
    loss_1 = photometric_loss(pr_full, inputs)
    loss_2 = photometric_loss(predicted, targets)
    return W_PR_FULL * loss_1 + W_PREDICT * loss_2, predicted

def saturated_frac(x):
    # fraction of pixels at/below -1 or at/above 1; if this goes to ~1, the enhancer collapsed
    return ((x <= -0.999) | (x >= 0.999)).float().mean().item()

for epoch in range(num_epochs):
    # ---- train ----
    model.train()
    total_train_loss = 0.0
    pbar = tqdm(train_dataloader, desc=f"epoch {epoch + 1}/{num_epochs}", dynamic_ncols=True)
    for i, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        loss, predicted = compute_loss(inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
        if i % 20 == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             pred_mean=f"{predicted.mean().item():.3f}",
                             sat=f"{saturated_frac(predicted):.3f}")
    train_loss = total_train_loss / len(train_dataloader)
    train_loss_list.append(train_loss)

    # ---- eval ----
    model.eval()
    total_test_loss, psnr_sum = 0.0, 0.0
    with torch.no_grad():
        for inputs, targets in tqdm(test_dataloader, desc="  eval", leave=False, dynamic_ncols=True):
            inputs, targets = inputs.to(device), targets.to(device)
            loss, predicted = compute_loss(inputs, targets)
            total_test_loss += loss.item()
            psnr_sum += psnr(predicted, targets).sum().item()
    test_loss = total_test_loss / len(test_dataloader)
    test_psnr = psnr_sum / len(test_dataset)
    test_loss_list.append(test_loss)
    test_psnr_list.append(test_psnr)
    tqdm.write(f"epoch {epoch + 1}: train_loss {train_loss:.5f}, test_loss {test_loss:.5f}, test PSNR {test_psnr:.2f} dB")

    # ---- early stopping ----
    if test_loss < best_test_loss:
        best_test_loss = test_loss
        best_model = copy.deepcopy(model.state_dict())  # deepcopy, otherwise it keeps updating
        best_epoch = epoch
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= early_stop_patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

model.load_state_dict(best_model)
print("best epoch:", best_epoch, " best test loss:", best_test_loss)


# In[ ]:


fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(train_loss_list, label="train loss")
ax[0].plot(test_loss_list, label="test loss")
ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(test_psnr_list, label="test PSNR (predict)")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("dB"); ax[1].legend()
plt.savefig('loss_curves.png', dpi=120); plt.close(); print('saved loss_curves.png')


# In[ ]:


os.makedirs("models", exist_ok=True)
PATH = f"models/nadim_enhance_photometric_mean_value_{mean_value}_{best_epoch}_epoches.pt"
torch.save(model.state_dict(), PATH)
print("saved:", PATH)


# ## Test
# 
# Run the setup cells (imports, loss/metrics, dataset, device, model) first, then set `PATH` to the checkpoint to evaluate.

# In[ ]:


# PATH = "models/nadim_enhance_photometric_mean_value_0.1_XX_epoches.pt"
model.load_state_dict(torch.load(PATH, map_location=device))
model.eval()

# optional LPIPS (downloads VGG weights on first use)
try:
    from lpipsPyTorch.modules.lpips import LPIPS
    lpips_net = LPIPS('vgg').to(device).eval()
except Exception as e:
    lpips_net = None
    print("LPIPS unavailable:", e)

metrics = {k: {"psnr": [], "ssim": [], "lpips": []} for k in ["input", "pr_full", "predict"]}
all_predict = []

with torch.no_grad():
    for inputs, targets in tqdm(test_dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        pr_full, predicted = model(inputs)
        all_predict.append(predicted.cpu())
        for name, img in [("input", inputs), ("pr_full", pr_full), ("predict", predicted)]:
            for b in range(img.shape[0]):
                p, g = img[b:b + 1], targets[b:b + 1]
                metrics[name]["psnr"].append(psnr(p, g).item())
                metrics[name]["ssim"].append(ssim(to01(p), to01(g)).item())
                if lpips_net is not None:
                    metrics[name]["lpips"].append(lpips_net(p, g).item())  # LPIPS expects [-1, 1]

all_predict = torch.cat(all_predict)

print(f"{'vs ground truth':<10} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
for name, m in metrics.items():
    lp = f"{np.mean(m['lpips']):8.4f}" if m['lpips'] else f"{'-':>8}"
    print(f"{name:<10} {np.mean(m['psnr']):8.2f} {np.mean(m['ssim']):8.4f} {lp}")


# In[ ]:


# visual comparison
def show(t):
    return to01(t).clamp(0, 1).permute(1, 2, 0).cpu().numpy()

idx = np.linspace(0, len(test_dataset) - 1, 4).astype(int).tolist()
fig, axes = plt.subplots(len(idx), 3, figsize=(12, 4 * len(idx)))
for r, i in enumerate(idx):
    inp, gt = test_dataset[i]
    for c, (title, img) in enumerate([("input", inp), ("predict", all_predict[i]), ("ground truth", gt)]):
        axes[r, c].imshow(show(img))
        axes[r, c].set_title(f"{title} {test_dataset.names[i]}")
        axes[r, c].axis("off")
plt.tight_layout()
plt.savefig('test_samples.png', dpi=120); plt.close(); print('saved test_samples.png')


# In[ ]:


# save enhanced test images
out_dir = "results_enhance_test"
os.makedirs(out_dir, exist_ok=True)
for i in range(len(all_predict)):
    Image.fromarray((show(all_predict[i]) * 255).round().astype(np.uint8)).save(os.path.join(out_dir, f"{test_dataset.names[i]}.png"))
print("saved", len(all_predict), "images to", out_dir)

