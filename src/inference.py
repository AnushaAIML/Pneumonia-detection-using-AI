import torch
from PIL import Image

from src.model import build_model
from src.preprocessing import get_test_transforms


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/best_model.pth"

CLASSES = [
    "NORMAL",
    "PNEUMONIA"
]


model = build_model()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()


def predict_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    transform = get_test_transforms()

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probs = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probs,
            1
        )

    return {
        "class": CLASSES[predicted.item()],
        "confidence": float(
            confidence.item()
        )
    }