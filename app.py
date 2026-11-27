"""
REAL-TIME JOB (Flask app)
Question -> FAISS retrieves relevant chunks -> Prompt -> Gemini -> JSON answer
"""
import os
from flask import Flask, render_template, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from google import genai

app = Flask(__name__)

# ---- Loaded once at startup (not on every request) ----
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)
my_vector_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,
)

# The API key is picked up automatically from the GOOGLE_API_KEY environment variable
client = genai.Client()

# If you get a "model not found" error, change MODEL_NAME
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-3.5-flash-lite")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    try:
        # Step 1 & 2: Read the question from the JSON request
        data = request.get_json()
        question = (data or {}).get("question", "").strip()
        if not question:
            return jsonify({"error": "Question is required"}), 400

        # Step 3 & 4: Get the relevant chunks from FAISS
        docs = my_vector_store.similarity_search(question, k=10)
        context = "\n\n".join(doc.page_content for doc in docs)

        # Debug: print in the terminal which pages FAISS returned
        print("\nQUESTION:", question)
        for d in docs:
            print("  -> page", d.metadata.get("page", 0) + 1)

        # Step 5: Build the prompt
        my_prompt = f"""
You are a question-answering assistant.

Answer the question using ONLY the information provided in the context.
Give the answer in only 2 lines.

Note: The context comes from a PDF and some words have broken spacing,
for example "T ata C onsul tancy S erv i ces" means "Tata Consultancy Services".
Read such text carefully and understand it before answering.
Also, the symbol "H" or "J" before "crore" in this PDF means the Rupee sign (₹ crore).

Rules:
1. Do not use your own knowledge.
2. Do not make up information.
3. If the answer is not in the context, say "I could not find this in the document."

Question: {question}

Context:
{context}
"""

        # Step 6: Send the prompt to Gemini
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=my_prompt,
        )

        # Step 7: Return the answer as JSON
        return jsonify({"result": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, port=port)
