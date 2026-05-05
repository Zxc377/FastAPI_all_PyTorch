import streamlit as st
import requests
from PIL import Image

def front_mnist():
    st.title("Numbers")

    api_url = "http://127.0.0.1:8000/predict/"

    uploaded_file = st.file_uploader("Загрузите", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        st.image(image, caption="Загруженное изображение", width=200)

        if st.button("Проверить"):
            files = {
                "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
            }

            try:
                response = requests.post(api_url, files=files)

                if response.status_code == 200:
                    pred = response.json()
                    st.success(f"Предсказанная цифра: {pred['Answer']}")
                else:
                    st.error(f"Ошибка API: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Не удалось подключиться к серверу API")

            except Exception as e:
                st.error(f"Произошла ошибка: {e}")