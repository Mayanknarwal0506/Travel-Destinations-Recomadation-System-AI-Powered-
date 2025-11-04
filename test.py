import requests
import json
from dotenv import load_dotenv
import os

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

# ✅ Use a publicly hosted working model
API_URL = "https://api-inference.huggingface.co/models/openchat/openchat-3.5-1210"


headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

def query(prompt):
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 100,
            "temperature": 0.7,
            "return_full_text": False
        }
    }

    response = requests.post(API_URL, headers=headers, data=json.dumps(payload))

    if response.status_code == 200:
        return response.json()[0]["generated_text"]
    else:
        return f"❌ Error from model API: {response.status_code} - {response.text}"

# Test it
print("Chatbot Answer (Open Model):")
print(query("Tell me something about hill stations"))
