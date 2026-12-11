import pandas as pd
from torchvision import datasets


ds = datasets.FashionMNIST(root="./data", train=True, download=True)