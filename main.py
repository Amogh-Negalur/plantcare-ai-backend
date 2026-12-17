
import os
import json
import base64
import urllib.request
import urllib.error
import time
import random

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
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
    return {
        "message": "PlantCare AI API is running",
        "status": "healthy"
    }


# =====================================================
# 1. PLANT DISEASE DETECTION
# =====================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing"
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    try:
        raw = await file.read()

        if not raw:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        if len(raw) > 8 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Image exceeds 8 MB limit"
            )

        image = Image.open(BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image.thumbnail((1200, 1200))

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=80)

        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to process this image"
        )

    prompt = """
You are an agricultural plant disease identification assistant.

Analyze the uploaded leaf image.

Identify:
1. Plant or crop species.
2. Most likely visible disease.
3. Two plausible alternative diagnoses if appropriate.

Rules:
- Only diagnose based on visible symptoms.
- Do not invent diseases.
- If the image is unclear, say so.
- If the leaf appears healthy, report healthy.
- If the plant cannot be identified, use Unknown.
- Confidence values are estimates, not calibrated probabilities.
- Return exactly three predictions when possible.
- Confidence values must be numeric from 0 to 100.
- Predictions must be ordered from most likely to least likely.
- Do not include explanations outside the JSON.

Return this JSON structure:

{
  "crop": "Tomato",
  "predictions": [
    {
      "disease": "Early Blight",
      "confidence": 75
    },
    {
      "disease": "Target Spot",
      "confidence": 15
    },
    {
      "disease": "Septoria Leaf Spot",
      "confidence": 10
    }
  ],
  "warning": "Visual identification is not laboratory confirmation."
}
"""

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_data
                        }
                    }
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "crop": {"type": "STRING"},
                    "predictions": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "disease": {"type": "STRING"},
                                "confidence": {"type": "NUMBER"}
                            },
                            "required": ["disease", "confidence"]
                        }
                    },
                    "warning": {"type": "STRING"}
                },
                "required": ["crop", "predictions", "warning"]
            },
            "temperature": 0.1,
            "maxOutputTokens": 1024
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

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        candidates = result.get("candidates", [])

        if not candidates:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned no diagnosis"
            )

        candidate = candidates[0]

        if candidate.get("finishReason") == "MAX_TOKENS":
            raise HTTPException(
                status_code=502,
                detail="Gemini response was truncated"
            )

        parts = candidate.get("content", {}).get("parts", [])

        response_text = "".join(
            part.get("text", "")
            for part in parts
        ).strip()

        if not response_text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response"
            )

        diagnosis = json.loads(response_text)

        crop = diagnosis.get("crop", "Unknown")
        predictions = diagnosis.get("predictions", [])

        if not predictions:
            raise HTTPException(
                status_code=502,
                detail="No predictions returned"
            )

        cleaned_predictions = []

        for item in predictions[:3]:
            disease = str(item.get("disease", "Unknown"))
            confidence = float(item.get("confidence", 0))

            confidence = max(0, min(100, confidence))

            cleaned_predictions.append({
                "disease": disease,
                "confidence": confidence
            })

        return {
            "success": True,
            "crop": crop,
            "predictions": cleaned_predictions,
            "warning": diagnosis.get(
                "warning",
                "Visual diagnosis is not laboratory confirmation."
            )
        }

    except HTTPException:
        raise

    except urllib.error.HTTPError as e:
        error_body = e.read().decode(
            "utf-8",
            errors="replace"
        )

        print("Gemini HTTP error:", e.code, error_body[:1500])

        raise HTTPException(
            status_code=502,
            detail=f"Gemini API returned HTTP {e.code}"
        )

    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Gemini request timed out"
        )

    except urllib.error.URLError as e:
        print("Gemini connection error:", str(e))

        raise HTTPException(
            status_code=502,
            detail="Could not connect to Gemini"
        )

    except json.JSONDecodeError as e:
        print("Gemini JSON parsing error:", str(e))

        raise HTTPException(
            status_code=502,
            detail="Gemini returned invalid JSON"
        )

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Unexpected prediction error: {str(e)}"
        )


# =====================================================
# 2. TREATMENT REQUEST MODEL
# =====================================================

class TreatmentRequest(BaseModel):
    crop: str = Field(min_length=1, max_length=100)
    disease: str = Field(min_length=1, max_length=150)


# =====================================================
# 3. AI TREATMENT RECOMMENDATIONS
# =====================================================

@app.post("/treatment")
async def get_treatment(data: TreatmentRequest):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing"
        )

    prompt = f"""
You are an agricultural plant health assistant.

Provide safe, practical treatment information.

Crop: {data.crop}
Detected disease: {data.disease}

Return these sections:

1. disease_summary
Explain the disease briefly.

2. organic_treatment
Give appropriate traditional and organic approaches.
Include prevention and plant-care suggestions.
Only suggest methods relevant to the identified disease.

3. chemical_treatment
Explain whether chemical treatment may be necessary.
Give only general information about treatment categories.
Do not recommend specific pesticide products or active ingredients.
Do not provide dosages, mixing instructions or application schedules.
Advise consulting a qualified agricultural expert.

4. prevention
Give practical prevention methods.

5. safety_warning
Explain that visual identification may be incorrect.
Tell users to follow local agricultural guidance and approved product labels.
Keep advice understandable for farmers.

If the disease is uncertain, clearly say confirmation is needed.
Never invent a treatment.
Do not claim that a treatment guarantees a cure.

Return valid JSON only, using this structure:

{{
    "disease_summary": "Short explanation",
    "organic_treatment": "Traditional and organic approaches",
    "chemical_treatment": "General chemical treatment guidance",
    "prevention": "Prevention methods",
    "safety_warning": "Important safety information"
}}
"""

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.2,
            "maxOutputTokens": 1200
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

    try:
        result = None

        for attempt in range(3):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=120
                ) as response:
                    result = json.loads(
                        response.read().decode("utf-8")
                    )

                break

            except urllib.error.HTTPError as e:
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise

                if attempt == 2:
                    raise

                wait_seconds = (
                    (2 ** attempt) + random.uniform(0, 0.5)
                )

                print(
                    f"Gemini treatment retry {attempt + 1}/2 "
                    f"after HTTP {e.code}. "
                    f"Waiting {wait_seconds:.1f}s"
                )

                time.sleep(wait_seconds)

        if result is None:
            raise HTTPException(
                status_code=502,
                detail="Gemini did not return a treatment"
            )

        candidates = result.get("candidates", [])

        if not candidates:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned no treatment"
            )

        candidate = candidates[0]

        if candidate.get("finishReason") == "MAX_TOKENS":
            raise HTTPException(
                status_code=502,
                detail="Treatment response was truncated"
            )

        parts = candidate.get("content", {}).get("parts", [])

        response_text = "".join(
            part.get("text", "")
            for part in parts
        ).strip()

        if not response_text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty treatment"
            )

        treatment = json.loads(response_text)

        required_sections = [
            "disease_summary",
            "organic_treatment",
            "chemical_treatment",
            "prevention",
            "safety_warning"
        ]

        if not all(
            isinstance(treatment.get(key), str)
            and treatment[key].strip()
            for key in required_sections
        ):
            raise HTTPException(
                status_code=502,
                detail="Treatment response is incomplete"
            )

        return {
            "success": True,
            "crop": data.crop,
            "disease": data.disease,
            "treatment": treatment
        }

    except HTTPException:
        raise

    except urllib.error.HTTPError as e:
        error_body = e.read().decode(
            "utf-8",
            errors="replace"
        )

        print(
            "Gemini treatment HTTP error:",
            e.code,
            error_body[:1500]
        )

        raise HTTPException(
            status_code=502,
            detail=f"Gemini API returned HTTP {e.code}"
        )

    except (TimeoutError, urllib.error.URLError):
        raise HTTPException(
            status_code=504,
            detail="Gemini treatment request timed out"
        )

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned invalid treatment JSON"
        )

    except Exception:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Unexpected treatment error"
        )
