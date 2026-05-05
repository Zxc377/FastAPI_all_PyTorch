from fastapi import APIRouter, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import joblib
from pydantic import BaseModel
from pathlib import Path



class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()

        self.first = nn.Sequential(
          nn.Conv2d(1, 16, kernel_size=3, padding=1),
          nn.ReLU(),
          nn.MaxPool2d(2)
    )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
    )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


check_image_app = APIRouter(prefix="/Mnist", tags=["MNIST Model"])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "torch_models"
model_path = MODEL_DIR / "model.pth"

model = CheckImage().to(device)
state = torch.load(model_path, map_location=device)
model.load_state_dict(state)
model.eval()




@check_image_app.post("/predict/")
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail="Файл кошулган жок!!!")

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transforms(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {"Answer": pred}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


