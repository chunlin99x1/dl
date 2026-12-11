import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from tqdm import tqdm
from model import  ResNet50
from dataset import get_dataloaders,NUM_CLASSES

epochs = 100
lr = 0.001


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model = ResNet50()
    model.to(device)

    train_loader, val_loader = get_dataloaders()

    # 使用 adm优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # (32,3,224,224)

    train_losses = []
    val_losses = []
    criterion = nn.CrossEntropyLoss()

    for epoch in tqdm(range(epochs), desc="Training"):
        # 开始训练
        model.train()
        train_loss_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()

        avg_train_loss = train_loss_sum / len(train_loader)
        train_losses.append(avg_train_loss)

        # 一边验证
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item()
                tqdm.write(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"train_loss: {loss:.4f} "
                )


        avg_val_loss = val_loss_sum / len(val_loader)
        val_losses.append(avg_val_loss)

        tqdm.write(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"train_loss: {avg_train_loss:.4f} val_loss: {avg_val_loss:.4f}"
        )

    # 绘制训练 / 验证损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="train_loss")
    plt.plot(range(1, len(val_losses) + 1), val_losses, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss_curve.png")
    plt.show()


if __name__ == "__main__":
    main()