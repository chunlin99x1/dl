import torch
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms

DATA_ROOT = "data"
BATCH_SIZE = 32
NUM_CLASSES = 102

def to_rgb(img):
    return img.convert("RGB")

train_tf = transforms.Compose([
    transforms.Lambda(to_rgb),
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Lambda(to_rgb),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_dataloaders(batch_size=BATCH_SIZE, num_workers=2):
    # Flowers102 官方 train/val 各只有1020张, 合并作训练集; test 6149张作验证
    train_part = datasets.Flowers102(
        root=DATA_ROOT, split="train", transform=train_tf, download=True
    )
    val_part = datasets.Flowers102(
        root=DATA_ROOT, split="val", transform=train_tf, download=True
    )
    test_set = datasets.Flowers102(
        root=DATA_ROOT, split="test", transform=val_tf, download=True
    )

    train_set = ConcatDataset([train_part, val_part])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(test_set, batch_size=batch_size,
                            num_workers=num_workers)
    return val_loader,train_loader


if __name__ == "__main__":
    train_loader, val_loader = get_dataloaders()
    print(f"训练集: {len(train_loader.dataset)}  验证集: {len(val_loader.dataset)}")
    print(f"类别数: {NUM_CLASSES}")
    x, y = next(iter(train_loader))
    print("batch 形状:", x.shape, y.shape)  # (32,3,224,224) (32,)
    print(y)