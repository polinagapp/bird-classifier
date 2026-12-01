# bird-classifier
Итоговая работа по ML: классификация видов птиц.
# Bird Classifier (Итоговая работа по ML)

Итоговая работа по машинному обучению: классификация видов птиц по фото. 
Проект состоит из нейросети (ResNet18), REST API (FastAPI) и веб-приложения (Streamlit).

## 1. Источник данных
*   **Ссылка:** [Kaggle - Bird Speciees Dataset](https://www.kaggle.com/datasets/rahmasleam/bird-speciees-dataset)
*   **Число объектов:** 811 изображений.
*   **Классы (6 шт):** AMERICAN GOLDFINCH, BARN OWL, CARMINE BEE-EATER, DOWNY WOODPECKER, EMPEROR PENGUIN, FLAMINGO.

## 2. Модель
*   **Архитектура:** ResNet18 (Transfer Learning).
*   **Фреймворк:** PyTorch.
*   **Обучение:** Ноутбук с процессом обучения находится в файле `notebook/train.ipynb`.

## 3. Как запустить проект
1. Создайте и активируйте виртуальное окружение: `python -m venv venv`
2. Установите зависимости: `pip install -r requirements.txt`
3. Запустите API (в первом терминале): `uvicorn api.main:app --reload`
4. Запустите приложение (во втором терминале): `streamlit run app/app.py`

## 4. API и документация
*   Swagger-документация доступна по адресу: `http://localhost:8000/docs`
*   Авторизация: Basic Auth (логин: `admin`, пароль: `secret`).

**Пример запроса cURL:**
```bash
curl -u admin:secret -X POST http://localhost:8000/predict -F "file=@test.jpg"
