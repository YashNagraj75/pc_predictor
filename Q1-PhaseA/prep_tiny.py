# Tiny ImageNet -> data/tiny-imagenet/tiny64.npz (uint8).   python prep_tiny.py <zip> <out dir>
import io, os, sys, zipfile
import numpy as np
from PIL import Image
src, out = sys.argv[1:]; z = zipfile.ZipFile(src); assert z.testzip() is None, "corrupt zip"
R = "tiny-imagenet-200/"; ids = [l.strip() for l in z.read(R + "wnids.txt").decode().split("\n") if l.strip()]; cls = {w: i for i, w in enumerate(sorted(ids))}; assert len(cls) == 200
rd = lambda n: np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"), np.uint8)
tr = sorted(n for n in z.namelist() if n.startswith(R + "train/") and n.endswith(".JPEG")); Xtr = np.stack([rd(n) for n in tr]); ytr = np.array([cls[n.split("/")[2]] for n in tr], np.int32)
va = [l.split("\t")[:2] for l in z.read(R + "val/val_annotations.txt").decode().split("\n") if l.strip()]; Xte = np.stack([rd(f"{R}val/images/{n}") for n, _ in va]); yte = np.array([cls[w] for _, w in va], np.int32)
assert Xtr.shape == (100000, 64, 64, 3) and Xte.shape == (10000, 64, 64, 3) and (np.bincount(ytr) == 500).all() and (np.bincount(yte) == 50).all()
f = Xtr.reshape(-1, 3).astype(np.float64) / 255; m, s = f.mean(0), f.std(0); print("mean", m.round(4), "std", s.round(4))
assert np.allclose(m, [0.4802, 0.4481, 0.3975], atol=2e-3) and np.allclose(s, [0.2770, 0.2691, 0.2821], atol=2e-3), "statistics differ from vit_ijepa.TINY_*"
os.makedirs(out, exist_ok=True); np.savez(os.path.join(out, "tiny64.tmp.npz"), Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte); os.replace(os.path.join(out, "tiny64.tmp.npz"), os.path.join(out, "tiny64.npz")); print("OK", len(tr), len(va))
