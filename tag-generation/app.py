from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import json
import requests
import google.generativeai as palm
from dotenv import load_dotenv

# ================= LOAD ENV VARIABLES =================
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

if not GOOGLE_API_KEY or not HF_API_TOKEN:
    raise ValueError("Missing API keys. Check your .env file.")

# ================= GOOGLE PALM CONFIG =================
palm.configure(api_key=GOOGLE_API_KEY)

models = [
    m for m in palm.list_models()
    if "generateText" in m.supported_generation_methods
]

model = models[0].name

# ================= PROMPT =================
OG_PROMPT = (
    "Give me a list of technology stack suitable for this project. "
    "Return ONLY valid JSON with keys: Frontend, Backend, Server Stack, "
    "Database, Microservices, Cloud Services."
)

# ================= FLASK APP =================
app = Flask(__name__)
CORS(app)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "default-secret-key")

# ================= HUGGING FACE CONFIG =================
API_URL = "https://api-inference.huggingface.co/models/mistralai/Mixtral-8x7B-Instruct-v0.1"
HEADERS = {
    "Authorization": f"Bearer {HF_API_TOKEN}"
}

# ================= IN-MEMORY STORE =================
stored_data = {}

# ================= UTILS =================
def hf_query(payload):
    response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()

# ================= ROUTES =================
@app.route("/api/gentext", methods=["POST"])
def generate_text():
    input_data = request.json

    if not input_data or "input_text" not in input_data:
        return jsonify({"error": "input_text is required"}), 400

    try:
        completion = palm.generate_text(
            model=model,
            prompt=input_data["input_text"] + " " + OG_PROMPT,
            temperature=0,
            max_output_tokens=800
        )

        result_text = completion.result

        # Extract JSON safely
        if "```json" in result_text:
            json_str = result_text.split("```json")[1].split("```")[0]
        else:
            return jsonify({"error": "Model did not return JSON"}), 500

        parsed_data = json.loads(json_str)

        tech_list = []
        for section in parsed_data.values():
            tech_list.extend(section.keys())

        return jsonify({
            "technologies": tech_list,
            "raw_json": parsed_data
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/save_data", methods=["POST"])
def save_data():
    global stored_data
    new_data = request.json or {}
    stored_data.update(new_data)
    return jsonify({"message": "Data saved successfully"})


@app.route("/api/get_data", methods=["GET"])
def get_data():
    return jsonify(stored_data)


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
