import cv2
import torch
import numpy as np

from PIL import Image

from src.model import build_model
from src.preprocessing import get_test_transforms


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "models/best_model.pth"


class GradCAM:

    def __init__(self, model):

        self.model = model
        self.gradients = None
        self.activations = None

        target_layer = (
            self.model.layer4[-1]
        )

        target_layer.register_forward_hook(
            self.save_activation
        )

        target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(
        self,
        module,
        input,
        output
    ):
        self.activations = output

    def save_gradient(
        self,
        module,
        grad_input,
        grad_output
    ):
        self.gradients = grad_output[0]

    def generate(self, image_tensor):

        output = self.model(image_tensor)

        pred_class = output.argmax(dim=1)

        self.model.zero_grad()

        output[:, pred_class].backward()

        gradients = (
            self.gradients
            .cpu()
            .data
            .numpy()[0]
        )

        activations = (
            self.activations
            .cpu()
            .data
            .numpy()[0]
        )

        weights = np.mean(
            gradients,
            axis=(1, 2)
        )

        cam = np.zeros(
            activations.shape[1:],
            dtype=np.float32
        )

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)

        cam = cv2.resize(
            cam,
            (224, 224)
        )

        cam = cam - np.min(cam)

        cam = cam / (
            np.max(cam) + 1e-8
        )

        return cam


def generate_heatmap(
    image_path
):

    model = build_model()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    image = Image.open(
        image_path
    ).convert("RGB")

    transform = get_test_transforms()

    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(DEVICE)

    gradcam = GradCAM(model)

    cam = gradcam.generate(tensor)

    original = cv2.imread(image_path)

    original = cv2.resize(
        original,
        (224, 224)
    )

    heatmap = np.uint8(
        255 * cam
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    return Image.fromarray(
        overlay
    )