import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from flask import Flask, Blueprint, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import os

# ✅ Load environment variables from .env
load_dotenv()

# ✅ Create Blueprint
chat_bp = Blueprint('chat', __name__)

# ✅ Initialize OpenAI client (new SDK style)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ✅ Load FAISS index and metadata from chatbot/data/
with open("data/disease_faiss_index.pkl", "rb") as f:
    index = pickle.load(f)
with open("data/disease_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

# ✅ Load sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

@chat_bp.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("question", "")
    if not question.strip():
        return jsonify({"error": "Empty question"}), 400
    
    if question.lower().strip() in ["ok", "okay", "thanks", "thank you"]:
      return jsonify({"answer": "You're welcome! Let me know if you have any skin-related concerns."})


    # Embed the question and find the nearest disease info
    question_vec = model.encode([question])
    _, indices = index.search(np.array(question_vec), k=1)
    top_disease = metadata[indices[0][0]]

    # Construct prompt for GPT
    context = (
    "You are a helpful medical assistant focused on dermatology. "
    "Only answer questions related to the following 7 skin conditions from the HAM10000 dataset. "
    "If the question is outside this scope, politely explain and offer to help with any of the 7 diseases.\n\n"
    f"Disease Name: {top_disease['name']}\n"
    f"Description: {top_disease['description']}\n"
    f"Recommendation: {top_disease['recommendation']}\n\n"
    f"User's question: {question}\n\n"
    "⚠️ If the question is unrelated to the 7 skin conditions, respond kindly with something like:\n"
    "'I'm here to help with questions about skin conditions like melanoma or basal cell carcinoma. "
    "Feel free to ask about any of the 7 diseases I know about.'"
)


    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": context}],
            temperature=0.4,
        )
        answer = response.choices[0].message.content
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ✅ Set up and run Flask app
app = Flask(__name__)
CORS(app, origins=["http://localhost:3000"])  # Allow requests from React
app.register_blueprint(chat_bp)

if __name__ == "__main__":
    print("✅ Chatbot service running at http://localhost:5002")
    app.run(port=5002, debug=True)
