from fastapi import APIRouter, HTTPException, UploadFile, File
import torch
import io
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path

from mysite.api.fashion import model_path

BASE_DIR = Path(__file__).resolve().parent

class CifarClassification(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128*4*4, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )
  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
])

app = APIRouter(prefix='/Cifar10', tags=['CIFAR10'])




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "torch_models"
model_path = MODEL_DIR / "cifar10.pth"


model = CifarClassification().to(device)
state = torch.load(model_path, map_location=device)
model.load_state_dict(state)
model.eval()


mapping = {
    0:'airplane',
    1:'auto',
    2:'bird',
    3:'cat',
    4:'deer',
    5:'dog',
    6:'frog',
    7:'horse',
    8:'ship',
    9:'truck'
}

@app.post("/predict001")
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="Файл пустой")

        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            pred = outputs.argmax(dim=1).item()

        return {"result": mapping[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
