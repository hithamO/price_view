# main.py
# Backend for the Price Checker App
# This file uses FastAPI to create a web server that processes image uploads.
# It now uses the OpenRouter API to access a compatible vision model.

import os
import httpx
import base64
import json
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional

# --- Configuration ---
# SECURE: The API key is now loaded from an environment variable.
# This prevents your secret key from being exposed in your code.
# You will need to set this variable in your terminal or hosting service.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    # This will stop the server from starting if the key is not found.
    raise ValueError("CRITICAL ERROR: The OPENROUTER_API_KEY environment variable is not set.")

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- Pydantic Models for API Response ---
# These models define the structure of the data we expect from the AI.
# This helps prevent errors if the AI returns something unexpected.

class StoreOffer(BaseModel):
    """Represents a single offer from an online store."""
    store_name: str = Field(..., description="Name of the online store.")
    price: float = Field(..., description="Price of the product at this store.")
    product_link: str = Field(..., description="Direct link to the product page.")
    rating: Optional[float] = Field(None, description="Store or product rating.")

class ProductAnalysis(BaseModel):
    """The main response model for the /search endpoint."""
    product_name: str = Field(..., description="Name of the identified product.")
    ethical_analysis: str = Field(..., description="AI-generated ethical analysis of the product/brand.")
    price_min: float = Field(..., description="The lowest price found for the product.")
    price_max: float = Field(..., description="The highest price found for the product.")
    currency: str = Field("USD", description="The currency of the prices.")
    store_offers: List[StoreOffer] = Field(..., description="A list of offers from different stores.")

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Price Checker API",
    description="API to analyze product images, get prices, and ethical insights using OpenRouter.",
    version="1.6.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Helper Functions ---

async def analyze_image_with_openrouter(image_bytes: bytes) -> ProductAnalysis:
    """
    Analyzes an image using a multimodal AI model via the OpenRouter API.
    """
    image_b64 = base64.b64encode(image_bytes).decode('utf-8')
    image_data_uri = f"data:image/jpeg;base64,{image_b64}"

    prompt = """
    Based on the image provided, perform the following tasks and return the result as a single, raw JSON object without any markdown formatting (e.g., ```json).
    1.  **Identify the Product**: Clearly identify the main product in the image.
    2.  **Simulate Price Scraping**: Act as a price scraping expert. Find 3-5 realistic price offers for this product from well-known online stores. Provide a minimum and maximum price as numbers, not strings.
    3.  **Ethical Analysis**: Provide a brief, neutral ethical analysis of the product's brand. Mention aspects like manufacturing, labor practices, or environmental impact.
    4.  **Format the Output**: Return a single JSON object matching this exact structure:
        {{
            "product_name": "...",
            "ethical_analysis": "...",
            "price_min": 0.00,
            "price_max": 0.00,
            "currency": "USD",
            "store_offers": [
                {{"store_name": "...", "price": 0.00, "product_link": "[https://example.com/product](https://example.com/product)", "rating": 4.5}},
                {{"store_name": "...", "price": 0.00, "product_link": "[https://example.com/product](https://example.com/product)", "rating": 4.2}}
            ]
        }}
    """

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "google/gemini-flash-1.5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_uri}}
                ]
            }
        ]
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        try:
            response = await client.post(OPENROUTER_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            
            api_response = response.json()
            
            json_text = api_response.get("choices", [{}])[0].get("message", {}).get("content")
            if not json_text:
                raise HTTPException(status_code=500, detail="OpenRouter returned an empty response.")

            if json_text.startswith("```json"):
                json_text = json_text.strip("```json\n").strip("```")

            product_data = ProductAnalysis.parse_raw(json_text)
            return product_data

        except httpx.HTTPStatusError as e:
            print("--- OPENROUTER API ERROR ---")
            print(f"Status Code: {e.response.status_code}")
            print(f"Response Body: {e.response.text}")
            print("----------------------------")
            raise HTTPException(status_code=500, detail=f"Error from OpenRouter API: {e.response.text}")
        except (ValidationError, json.JSONDecodeError) as e:
            print("--- JSON PARSING ERROR ---")
            print(f"Failed to parse AI response: {e}")
            print(f"Raw response from AI: {json_text}")
            print("--------------------------")
            raise HTTPException(status_code=500, detail="The AI returned data in an unexpected format.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

# --- API Endpoint ---

@app.post("/search", response_model=ProductAnalysis)
async def search(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    image_bytes = await file.read()
    product_analysis = await analyze_image_with_openrouter(image_bytes)

    if not product_analysis:
        raise HTTPException(status_code=500, detail="Failed to get analysis from the AI model.")
        
    return product_analysis

@app.get("/")
def read_root():
    return {"message": "Welcome to the Price Checker API. Use the /search endpoint to upload an image."}
