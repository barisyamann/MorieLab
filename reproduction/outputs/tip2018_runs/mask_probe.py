import sys; sys.path.insert(0, "/Users/baris/Projects/MoireLab/python")
import torch, numpy as np, m3_tip as T
from transforms.custom_fft import fft2d
from pathlib import Path
st = torch.load("/Users/baris/Projects/MoireLab/outputs/tip2018_runs/TIP_E4/best_ema.pt", map_location="cpu", weights_only=False)
cfg = T.Config(tex_depth=3, features=56, fourier_front=True); m = T.build_model(cfg); m.load_state_dict(st["ema"]); m.eval()
root = Path("/Users/baris/Projects/MoireLab/data/tip2018_sample")
import csv
rows = list(csv.DictReader(open(root/"test/manifest.csv")))
items = [("test/shard_00000", int(r["row"]), r["name"]) for r in rows]
ds = T.EvalSet(root, items)
x = torch.stack([ds[i][0] for i in range(len(items))]); y = torch.stack([ds[i][1] for i in range(len(items))])
with torch.no_grad():
    m.fourier_bypass=False; a = T._forward(m, x, torch.device("cpu")); M = m.last_mask; f = m.last_filtered
    m.fourier_bypass=True; b = T._forward(m, x, torch.device("cpu"))
print("filtered vs input: max |diff| (8-bit levels)", float((f-x).abs().max()*255), " mean", float((f-x).abs().mean()*255))
print("output with vs without filter: max", float((a-b).abs().max()*255), "mean", float((a-b).abs().mean()*255))
H = 256; fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(H)[None, :]; r = np.sqrt(fy**2 + fx**2)
re, im = fft2d(x, norm="ortho"); E = (re**2+im**2).mean((0,1)).numpy(); Mm = M.mean((0,1)).numpy()
ry, rx = fft2d(y, norm="ortho"); Ey = (ry**2+rx**2).mean((0,1)).numpy()
print("radial band | mask mean | share of input energy | input/target energy")
edges = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.71]
Et = E.copy(); Et[0,0] = 0
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (r >= lo) & (r < hi) & (r > 0)
    print(f"{lo:.2f}-{hi:.2f}  {Mm[s].mean():.3f}  {Et[s].sum()/Et.sum()*100:8.4f}%  {E[s].sum()/Ey[s].sum():.2f}")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
ax[0].imshow(np.fft.fftshift(np.log(E+1e-12)), cmap="magma"); ax[0].set_title("input log spectrum (mean of 24)")
im1 = ax[1].imshow(np.fft.fftshift(Mm), cmap="viridis", vmin=0.4, vmax=1); ax[1].set_title("learned mask (mean)"); plt.colorbar(im1, ax=ax[1])
ax[2].imshow(np.fft.fftshift(np.log(E/(Ey+1e-12))), cmap="coolwarm", vmin=-1, vmax=1); ax[2].set_title("log(input/target energy)")
for a_ in ax: a_.axis("off")
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=110)
