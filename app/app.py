import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Bird Classifier")
st.title("Классификатор птиц")
st.write("Загрузите изображение птицы, и нейросеть определит ее вид.")

uploaded_file = st.file_uploader("Выберите картинку (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Загруженное изображение", width=300)
    
    if st.button("Определить вид"):
        with st.spinner("Отправка на сервер и анализ..."):
            # Состояние загрузки
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                # Отправляем запрос на API с базовой авторизацией (admin / secret)
                response = requests.post(
                    f"{API_URL}/predict", 
                    files=files, 
                    auth=("admin", "secret")
                )
                
                if response.status_code == 200:
                    data = response.json()
                    st.success(f"**Результат:** {data['prediction']}")
                    st.info(f"**Уверенность:** {data['confidence'] * 100:.2f}%")
                    
                    st.write("Топ-3 предсказания:")
                    for item in data['top_k']:
                        st.progress(item['confidence'], text=f"{item['class']} — {item['confidence']*100:.1f}%")
                else:
                    # Состояние ошибки
                    error_msg = response.json().get("detail", "Неизвестная ошибка")
                    st.error(f"Ошибка сервера ({response.status_code}): {error_msg}")
            except requests.exceptions.ConnectionError:
                st.error("Ошибка: Сервер API не запущен. Запустите его в другом терминале.")
            except Exception as e:
                st.error(f"Ошибка при отправке: {e}")