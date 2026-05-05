from fastapi import APIRouter, UploadFile, File, HTTPException
import io
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path


class CheckDress(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 16),  # <-- точно под веса
            nn.ReLU(),
            nn.Linear(16, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


check_dress_app = APIRouter(prefix='/Fashion', tags=['FASHION MODEL'])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "torch_models"
model_path = MODEL_DIR / "fashion.pth"

model = CheckDress().to(device)
state = torch.load(model_path, map_location=device)
model.load_state_dict(state)
model.eval()


forms = {
    0: 'T-shirt/top',
    1: 'Trouser',
    2: 'Pullover',
    3: 'Dress',
    4: 'Coat',
    5: 'Sandal',
    6: 'Shirt',
    7: 'Sneaker',
    8: 'Bag',
    9: 'Ankle boot'
}


@check_dress_app.post("/predict/")
async def predict(image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Файл не должен быть пустым")

        img = Image.open(io.BytesIO(image_bytes))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred_index = y_pred.argmax(dim=1).item()
            pred_label = forms.get(pred_index, "Unknown")

        return {"Answer": pred_label}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
