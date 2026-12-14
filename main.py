import os
import json
import base64
import urllib.request
import urllib.error

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from io import BytesIO

app = FastAPI(title="PlantCare AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


@app.get("/")
def home():
    return {"message": "PlantCare AI API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(500, "Gemini API key is missing")

    try:
        raw = await file.read()

        if not raw or len(raw) > 8 * 1024 * 1024:
            raise HTTPException(400, "Invalid image or image too large")

        image = Image.open(BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1600, 1600))

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88)

        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        prompt = """
You are an agricultural plant disease screening assistant.

Carefully examine the attached leaf photograph.

Identify:
1. Crop name.
2. Most likely disease or healthy condition.
3. Up to three possible diagnoses.
4. Visible evidence supporting each diagnosis.

Do not invent symptoms or diseases.
Do not assume every damaged leaf has an infectious disease.
Consider nutrient deficiencies and environmental stress.

If the image is unclear, say so.
If the disease cannot be identified reliably, return low confidence.

Return ONLY valid JSON in this format:

{
  "crop": "crop name or unknown",
  "predictions": [
    {
      "disease": "disease name",
      "confidence": 70,
      "reason": "visible evidence"
    }
  ],
  "warning": "uncertainty or additional information"
}

Confidence must be an approximate AI assessment, not a
statistically measured probability. Do not claim certainty.
"""

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_data
                        }
                    }
                ]
            }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
                "maxOutputTokens": 700
            }
        }

        url = (
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{MODEL}:generateContent"
        )

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key
            },
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read())

        text = result["candidates"][0]["content"]["parts"][0]["text"]
        diagnosis = json.loads(text)

        predictions = diagnosis.get("predictions", [])

        if not predictions:
            raise ValueError("No diagnosis returned")

        return {
            "success": True,
            "crop": diagnosis.get("crop", "Unknown"),
            "predictions": [
                {
                    "disease": item["disease"],
                    "confidence": max(
                        0, min(100, float(item["confidence"]))
                    )
                }
                for item in predictions[:3]
            ],
            "warning": diagnosis.get("warning", "")
        }
    
    except HTTPException:
        raise

    except urllib.error.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error: HTTP {e.code}"
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Image analysis failed: {str(e)}"
        )

        status_code=500,
        detail=f"Image analysis failed: {str(e)}"
    )

