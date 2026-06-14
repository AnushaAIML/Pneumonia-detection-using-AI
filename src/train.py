import os
import copy

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from torch.utils.tensorboard import SummaryWriter

from src.dataset import create_dataloaders
from src.model import build_model

TRAIN_DIR = "data/chest_xray/train"
VAL_DIR = "data/chest_xray/val"
TEST_DIR = "data/chest_xray/test"

MODEL_PATH = "models/best_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):
    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, preds = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (preds == labels).sum().item()

    acc = correct / total

    return running_loss / len(loader), acc


def validate(
    model,
    loader,
    criterion
):
    model.eval()

    running_loss = 0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, preds = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                preds == labels
            ).sum().item()

    acc = correct / total

    return running_loss / len(loader), acc


def main():

    os.makedirs("models", exist_ok=True)

    os.makedirs(
        "outputs/checkpoints",
        exist_ok=True
    )

    writer = SummaryWriter(
        "outputs/logs"
    )

    (
        train_loader,
        val_loader,
        _,
        classes
    ) = create_dataloaders(
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        BATCH_SIZE
    )

    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.1
    )

    best_acc = 0

    patience = 5
    counter = 0

    best_weights = copy.deepcopy(
        model.state_dict()
    )

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step()

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Acc={train_acc:.4f} "
            f"Val Acc={val_acc:.4f}"
        )

        writer.add_scalar(
            "Loss/train",
            train_loss,
            epoch
        )

        writer.add_scalar(
            "Loss/val",
            val_loss,
            epoch
        )

        writer.add_scalar(
            "Accuracy/train",
            train_acc,
            epoch
        )

        writer.add_scalar(
            "Accuracy/val",
            val_acc,
            epoch
        )

        if val_acc > best_acc:

            best_acc = val_acc

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                best_weights,
                MODEL_PATH
            )

            counter = 0

        else:

            counter += 1

        if counter >= patience:

            print(
                "Early stopping triggered."
            )

            break

    writer.close()

    print(
        f"Best Validation Accuracy: "
        f"{best_acc:.4f}"
    )


if __name__ == "__main__":
    main()