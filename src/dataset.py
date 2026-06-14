from torchvision import datasets
from torch.utils.data import DataLoader

from src.preprocessing import (
    get_train_transforms,
    get_test_transforms,
)

def create_dataloaders(
    train_dir,
    val_dir,
    test_dir,
    batch_size=32,
):

    train_dataset = datasets.ImageFolder(
        train_dir,
        transform=get_train_transforms(),
    )

    val_dataset = datasets.ImageFolder(
        val_dir,
        transform=get_test_transforms(),
    )

    test_dataset = datasets.ImageFolder(
        test_dir,
        transform=get_test_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes,
    )