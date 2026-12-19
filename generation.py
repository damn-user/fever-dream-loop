import torch
import torch.nn as nn
import imageio
import numpy as np
from PIL import Image

class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.G = nn.Sequential(
            nn.Linear(in_features=100, out_features=256 * 6 * 6),
            nn.ReLU(),
            nn.Unflatten(dim=1, unflattened_size=(256, 6, 6)),
            nn.ConvTranspose2d(
                in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(
                in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(
                in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(
                in_channels=32, out_channels=3, kernel_size=4, stride=2, padding=1
            ),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.G(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.E = nn.Sequential(
            nn.Conv2d(
                in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1
            ),
            nn.LeakyReLU(0.2),
            nn.Conv2d(
                in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(
                in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(
                in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(in_features=256 * 6 * 6, out_features=100),
        )

    def forward(self, x):
        return self.E(x)


Gen = Generator().cpu()
Enc = Encoder().cpu()

Gen.load_state_dict(torch.load("gen_w.pth", map_location="cpu"))
Enc.load_state_dict(torch.load("enc_w.pth", map_location="cpu"))

Gen.eval()
Enc.eval()

noise = torch.randn(100)
noise = noise.unsqueeze(0)
velocity = torch.zeros_like(noise)

writer = imageio.get_writer("fever_dream_vid.mp4", fps=30)

with torch.no_grad():
    for f in range(300):
        img = Gen(noise)

        frame = ((img.squeeze(0) + 1) / 2).clamp(0, 1) * 255
        frame = frame.byte().permute(1, 2, 0).cpu().numpy()
        frame = Image.fromarray(frame).resize((384, 384), Image.Resampling.NEAREST)

        writer.append_data(np.array(frame))

        enc_noise = Enc(img)
        velocity = 0.97 * velocity + torch.randn_like(enc_noise) * 0.15
        noise = 0.85 * enc_noise + 0.15 * velocity
        noise = ((noise - noise.mean()) / (noise.std() + 1e-8))

writer.close()
print("done")