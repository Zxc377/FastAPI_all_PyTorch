import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from cifar10_st import app_cifar10_st
from fashion_st import fashion_st
from front_mnist import front_mnist
from flowers_st import check_flowers
from food_st import check_foods
from cifar100_st import app_cifar100_st
from imagesc_st import check_image
with st.sidebar:
    st.title("Pytorch All Models Front")
    name = st.radio("Dl Models:", ['Info','CIFAR10','Fashion','MNIST', 'Flowers', 'Food', 'CIFAR100', 'ImageNet'])


if name == "Info":
    st.title('Welcome')
    st.markdown("""
    * CIFAR10 — угадывание предметов 
    * Fashion — Распознание Одежд
    * MNIST — Распознание цифр
    * Flowers - Угадывание цветков
    * Food - Распознает Фаст фуд
    * CIFAR100 - Угадает все
    * Image - Угадает картины
    """)

elif name == "CIFAR10":
    app_cifar10_st()

elif name == "FASHION":
    fashion_st()

elif name == "MNIST":
    front_mnist()

elif name == "Flowers":
    check_flowers()

elif name == "Food":
    check_foods()

elif name == "CIFAR100":
    app_cifar100_st()

elif name == "ImageNet":
    check_image()