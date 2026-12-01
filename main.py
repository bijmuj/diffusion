import torch

from configs import MODEL_CONFIG, TIMESTEP_CONFIG
from model import UNet


def main():
    model = UNet(MODEL_CONFIG, TIMESTEP_CONFIG).to("cuda")
    a = torch.randn((1, 3, 256, 256), dtype=torch.float32).to("cuda")
    print(model(a, 100).shape)


if __name__ == "__main__":
    main()
