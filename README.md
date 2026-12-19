# 🌀 fever-dream-loop

> **Recursive GAN feedback loop in PyTorch that turns latent noise into infinite, morphing fever-dream videos in the aesthetic of early 2015-era neural networks.**

<p align="center">
  <img src="test_gif/fever_dream_vid.gif" alt="Fever Dream Loop Demo 1" width="260" />
  <img src="test_gif/fever_dream_vid1.gif" alt="Fever Dream Loop Demo 2" width="260" />
  <img src="test_gif/fever_dream_vid2.gif" alt="Fever Dream Loop Demo 3" width="260" />
</p>

<div align="center">
<table>
  <tr>
    <td width="420">

[https://github.com](https://github.com/user-attachments/assets/110b228b-0792-489e-9f5b-304dbdb78a9c)

    </td>
  </tr>
</table>
</div>

## 💡 Concept & How It Works

This project is a recursive video sequel to [**fever-dream-dcgan**](https://github.com/damn-user/fever-dream-dcgan). Instead of simply walking through random noise, it locks two neural networks into an endless **"broken telephone" feedback loop**:

1. **Generator (`Gen`):** Takes a 100-dimensional latent vector and renders a raw `96×96` RGB frame.
2. **Encoder (`Enc`):** Takes the generated frame and tries to reverse-engineer it back into the original 100D noise vector (GAN Inversion).
3. **Momentum Drift:** A slight velocity-based perturbation (`0.85 * enc_noise + 0.15 * velocity`) and distribution normalization are applied to the predicted vector.
4. **Loop:** The shifted vector goes back into the Generator for the next frame.

Because the Encoder never reconstructs the latent vector with 100% accuracy, tiny errors accumulate and mutate over time—causing shapes, colors, and surreal silhouettes to organically melt and morph into one another.

---

## ✨ Features

- **Pure PyTorch Architecture:** Lightweight custom `Generator`, `Discriminator`, and `Encoder` built from scratch (`96×96` native resolution, upscaled to `384×384` using `NEAREST` neighbor resampling to preserve crisp retro pixels).
- **Ready Out of the Box:** Pre-trained 80-epoch weights (`gen_w.pth` & `enc_w.pth`) are included right in the root directory and run smoothly on CPU or GPU.
- **Additional Checkpoints in Releases:** Want more chaotic, early-stage hallucinations? Download intermediate checkpoints (`epochs 10–70`) from the [**Releases**](https://github.com/damn-user/fever-dream-loop/releases) page.
- **Direct Video/GIF Rendering:** Streams frames directly into `.mp4` or `.gif` via `imageio` without cluttering your disk with hundreds of temporary image files.

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/damn-user/fever-dream-loop.git
cd fever-dream-loop
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate a video
Make sure `gen_w.pth` and `enc_w.pth` are in the root directory, then run:
```bash
python generation.py
```
This will generate a 10-second (`300` frames at `30 fps`) hallucination video saved as `fever_dream_vid.mp4`.

---

## 📦 Using Alternative Checkpoints (Releases)

You can download earlier training checkpoints (`epochs 10–70`) from the [**Releases**](https://github.com/damn-user/fever-dream-loop/releases) tab to experiment with different levels of visual abstraction:

1. Download a **matching pair** of weights from the same epoch (e.g., `gen_w_60.pth` and `enc_w_60.pth`). *⚠️ Do not mix Generator and Encoder weights from different epochs.*
2. Rename them to `gen_w.pth` and `enc_w.pth` (or update the paths in `generation.py`).
3. Run `python generation.py`.

---

## 🧠 Training From Scratch

If you want to train the Generator–Discriminator–Encoder trio on your own dataset:

1. Place your image dataset inside an `archive/` folder (structured for `torchvision.datasets.ImageFolder`).
2. Run the training script:
```bash
python learn.py
```
The script trains all three networks simultaneously for 80 epochs (using one-sided label smoothing `0.9` for stability) and saves `gen_w.pth` and `enc_w.pth`.

---

## 📁 Project Structure

```text
fever-dream-loop/
├── test_gif/                # Sample generated animations
│   ├── fever_dream_vid.gif
│   ├── fever_dream_vid1.gif
│   └── fever_dream_vid2.gif
├── gen_w.pth                # Default Generator weights (epoch 80)
├── enc_w.pth                # Default Encoder weights (epoch 80)
├── generation.py            # Video generation script (inference)
├── learn.py                 # Full training loop (Gen + Dis + Enc)
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🔗 Related Project

- [**fever-dream-dcgan**](https://github.com/damn-user/fever-dream-dcgan) — The original static image generator that inspired this recursive video loop.
