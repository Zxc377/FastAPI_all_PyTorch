from fastapi import  HTTPException, UploadFile, File, APIRouter
import uvicorn
import torch
import torch.nn as nn
from pathlib import Path
from torchvision import transforms
from PIL import Image
import io
from torchvision.models import resnet18

class CheckScene(nn.Module):
    def init(self):
        super().init()
        self.first = nn.Sequential(
            nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,64,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128,128,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128,256,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256,256,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256,256,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256,512,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512,512,kernel_size=3,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512,512,kernel_size=3,padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512*2*2,512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512,100),
        )
    def forward(self,x):
        x = self.first(x)
        x = self.second(x)
        return x

transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
image_router = APIRouter(prefix='/images', tags=['images'])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "torch_models"
model_path = MODEL_DIR / "imageScene.pth"

model = CheckScene().to(device)
state = torch.load(model_path, map_location=device)
model.eval()


mapping = {
    0: 'buildings',
    1: 'forest',
    2: 'glacier',
    3: 'mountain',
    4: 'sea',
    5: 'street'
}

@image_router.post("/predict")
async def check_scene(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="Файл пустой")

        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img_tensor = transform_train(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            pred = outputs.argmax(dim=1).item()

        return {"result": mapping[pred]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

