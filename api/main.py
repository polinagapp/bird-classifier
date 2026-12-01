from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image
import torch
import torchvision.models as models
import json
import io
import os
import traceback

from api.config import MODEL_PATH, CLASSES_PATH, API_USER, API_PASSWORD, MAX_UPLOAD_MB
from api.preprocessing import preprocess_image

app = FastAPI(title="Bird Classifier API")
security = HTTPBasic()

# Глобальные переменные (модель грузится 1 раз при старте)
model = None
classes = []
MODEL_READY = False

@app.on_event("startup")
def load_model():
    global model, classes, MODEL_READY
    try:
        # Загружаем классы
        with open(CLASSES_PATH, "r") as f:
            classes = json.load(f)
        
        # Создаем архитектуру и грузим веса
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(512, len(classes))
        # map_location="cpu" важен, если ты обучал на GPU в Colab, а запускаешь на компе
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
        MODEL_READY = True
        print("Модель успешно загружена!")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        MODEL_READY = False

# Авторизация
def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    if credentials.username != API_USER or credentials.password != API_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Basic"},
        )

# GET /info
@app.get("/info")
def get_info():
    if not MODEL_READY:
        raise HTTPException(status_code=503, detail="Модель не готова")
    return {"classes": classes, "input_size": [1, 3, 224, 224]}

# POST /predict
@app.post("/predict")
async def predict(file: UploadFile = File(...), credentials: HTTPBasicCredentials = Depends(verify_credentials)):
    if not MODEL_READY:
        raise HTTPException(status_code=503, detail="Модель не готова")
        
    # Проверка размера файла (413)
    file.file.seek(0, os.SEEK_END)
    file_size = file.file.tell()
    if file_size > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Файл слишком большой. Максимум {MAX_UPLOAD_MB} МБ")
    file.file.seek(0)

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        tensor = preprocess_image(image)
    except Exception:
        raise HTTPException(status_code=400, detail="Битый файл. Загрузите корректное изображение.")

    try:
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            
            # Получаем top-3
            top3_prob, top3_idx = torch.topk(probabilities, 3)
            
            result = []
            for i in range(3):
                idx = top3_idx[i].item()
                result.append({"class": classes[idx], "confidence": round(top3_prob[i].item(), 4)})
                
        return {"prediction": result[0]["class"], "confidence": result[0]["confidence"], "top_k": result}
    except Exception as e:
        # ВЫВОДИМ ОШИБКУ В ТЕРМИНАЛ, ЧТОБЫ ПОНЯТЬ, ЧТО СЛОМАЛОСЬ
        print("\n" + "="*50)
        print("ОШИБКА ПРИ ИНФЕРЕНСЕ (PREDICT):")
        traceback.print_exc()
        print("="*50 + "\n")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера")