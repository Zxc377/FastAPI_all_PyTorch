from fastapi import FastAPI
import uvicorn
from mysite.api import cifar10, fashion, mnist, flowers, food, cifar100, imagesc


all_models_app = FastAPI()
all_models_app.include_router(cifar10.app)
all_models_app.include_router(fashion.check_dress_app)
all_models_app.include_router(mnist.check_image_app)
all_models_app.include_router(flowers.flower_router)
all_models_app.include_router(food.foods_router)
all_models_app.include_router(cifar100.cifar100_router)
all_models_app.include_router(imagesc.image_router)



if __name__ == "__main__":
    uvicorn.run(all_models_app, host="127.0.0.1", port=8000)