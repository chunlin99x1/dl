import pandas as pd
from sklearn.datasets import make_moons
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm




transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_set  = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_set, batch_size=64, shuffle=False)

# # 查看第一个batch的数据
# for images, labels in train_loader:
#     print(images.shape)
#     plt.imshow(images[0].numpy().squeeze(), cmap='gray',interpolation='None')
#     plt.show()
#     print(labels.shape)
#     break

# 定义模型

model = nn.Sequential(
    nn.Conv2d(1, 10, kernel_size=5, stride=1,padding=2),
    nn.ReLU(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Conv2d(10, 20, kernel_size=5, stride=1,padding=2),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(980,128),
    nn.Dropout(0.5),
    nn.ReLU(),
    nn.Linear(128,10)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
num_epochs = 10


for epoch in tqdm(range(num_epochs)):
    model.train()
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
    print(f'Accuracy: {correct/len(test_set):.4f}')















