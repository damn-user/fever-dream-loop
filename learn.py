import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import imageio
import numpy as np
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"run on {device}")

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)

dataset = datasets.ImageFolder(root="archive", transform=transform)
dataLoad = DataLoader(dataset, batch_size=128, shuffle=True)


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


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.D = nn.Sequential(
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
            nn.Linear(in_features=256 * 6 * 6, out_features=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.D(x)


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


Gen = Generator().to(device)
Dis = Discriminator().to(device)
Enc = Encoder().to(device)

gen_opt = optim.Adam(Gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
dis_opt = optim.Adam(Dis.parameters(), lr=0.0002, betas=(0.5, 0.999))
enc_opt = optim.Adam(Enc.parameters(), lr=0.001)

Tloss_gd = nn.BCELoss()
Tloss_enc = nn.MSELoss()

ech = 80

for ep in range(ech):
    for image, _ in dataLoad:
        image = image.to(device)

        dis_opt.zero_grad()
        Dpred = Dis(image)
        Dloss_r = Tloss_gd(Dpred, torch.full_like(Dpred, 0.9))

        noise = torch.randn(128, 100, device=device)

        gen_opt.zero_grad()
        Gpred = Gen(noise)

        Dpred = Dis(Gpred.detach())
        Dloss_f = Tloss_gd(Dpred, torch.zeros_like(Dpred))
        Dloss = (Dloss_r + Dloss_f) / 2
        Dloss.backward()
        dis_opt.step()

        Dpred = Dis(Gpred)
        Gloss = Tloss_gd(Dpred, torch.ones_like(Dpred))
        Gloss.backward()
        gen_opt.step()

        enc_opt.zero_grad()
        Epred = Enc(Gpred.detach())
        Eloss = Tloss_enc(Epred, noise)
        Eloss.backward()
        enc_opt.step()

    print(f"ech: {ep + 1} / {ech}")

Gen.eval()
Enc.eval()
Dis.eval()

noise = torch.randn(100, device=device)
noise = noise.unsqueeze(0)

velocity = torch.zeros_like(noise)

torch.save(Enc.state_dict(), "enc_w.pth")
torch.save(Gen.state_dict(), "gen_w.pth")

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
