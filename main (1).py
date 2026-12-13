
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO
from transformers import pipeline

plant_model = pipeline(
    "image-classification",
    model="neghani/plantvillage-mobilenetv2",
    revision="v1.0"
)

app = FastAPI(title="PlantCare AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "PlantCare AI API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(
        BytesIO(await file.read())
    ).convert("RGB")

    results = plant_model(image, top_k=5)

    return {
        "success": True,
        "predictions": [
            {
                "disease": item["label"],
                "confidence": round(item["score"] * 100, 2)
            }
            for item in results
        ]
    }
