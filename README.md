# atlas-mini-h

A recto surface model for the CT scans of the Herculaneum scrolls, trained on
[ATLAS 15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k).
Weights: [Qualzz20/atlas-mini-h](https://huggingface.co/Qualzz20/atlas-mini-h).

It is the DINOvol backbone of the Vesuvius Challenge
([scrollprize/g256_compassrope_qknorm_step_781000](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000))
with a small 3D U-Net decoder. For every voxel of a CT block it predicts the recto surface band (about 3 voxels wide,
kept apart between touching sheets) and the surface normal.

## Setup

```bash
git clone https://github.com/Qualzz/atlas-mini-h && cd atlas-mini-h
git clone --filter=blob:none --sparse https://github.com/ScrollPrize/villa
git -C villa checkout f05d1c52784fff342df1ce7dd9d35b397fac2e0e && git -C villa sparse-checkout set dinovol
pip install -r requirements.txt        # install torch for your CUDA first if needed (pytorch.org)
export PYTHONPATH=$PWD/villa/dinovol
```

## Predict

```python
import numpy as np
from model import AtlasMiniH, predict

model = AtlasMiniH.from_pretrained().cuda()          # downloads the base backbone (2.6 GB) and the weights
ct = np.asarray(volume[z:z + 128, y:y + 128, x:x + 128])   # uint8 block of a scan (z, y, x)
band, normal = predict(model, ct)                    # (128, 128, 128) probability, (3, 128, 128, 128) x y z normal
```

Trained on 128³ blocks; for larger volumes predict overlapping 128³ tiles, or call `predict_volume(model, volume)`, which
blends them (linear ramp, stride 96) on the GPU and needs about 20 bytes of VRAM per voxel.
`predict_volume(model, volume, normals=False, dtype=torch.float16)` skips the normal head and returns the band only, as
float16 cast on the GPU.

## Train

```bash
python train.py --out runs/atlas-mini-h
```

One GPU with 24 GB. The script:

1. reads ATLAS 15k from the Hugging Face Hub and picks two 128³ windows per surface (1 in 11 tiles of 1024³ held out
   for validation);
2. reads the CT of each window from the public Vesuvius Challenge scans and draws its targets from all the surfaces
   crossing it, into `runs/atlas-mini-h/windows`;
3. trains 12k steps with the backbone frozen, then 8k steps with its last 4 blocks, and writes the EMA weights with
   the best validation dice to `runs/atlas-mini-h/atlas-mini-h.safetensors`.

Each stage restarts where it stopped. `python train.py --help` lists the options; `--max-windows 50 --steps 40`
runs a quick test.

## License

Code: MIT. Weights: CC BY-NC 4.0, like the dataset. The base backbone is the Vesuvius Challenge's and is downloaded
from its own repository.
