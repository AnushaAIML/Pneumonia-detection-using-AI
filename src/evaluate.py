import torch
from tqdm import tqdm

from src.model import build_model
from src.dataset import create_dataloaders


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/best_model.pth"

TRAIN_DIR = "data/chest_xray/train"
VAL_DIR = "data/chest_xray/val"
TEST_DIR = "data/chest_xray/test"


def evaluate():

    _, _, test_loader, classes = create_dataloaders(
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        batch_size=32
    )

    model = build_model()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in tqdm(test_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, preds = torch.max(
                outputs,
                1
            )

            total += labels.size(0)

            correct += (
                preds == labels
            ).sum().item()

    accuracy = correct / total

    print(
        f"Test Accuracy: {accuracy:.4f}"
    )


if __name__ == "__main__":
    evaluate()