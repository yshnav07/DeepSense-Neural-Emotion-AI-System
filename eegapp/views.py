import os
import torch
import joblib
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from django.conf import settings
from django.shortcuts import render, redirect
from django.http import HttpResponseRedirect
from django.views.decorators.cache import never_cache

from .eeg_model import EEGCNNLSTM

from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2:1b"

MODEL_PATH = os.path.join(settings.BASE_DIR, "eegproj", "models", "eeg_cnn_lstm.pth")
SCALER_PATH = os.path.join(settings.BASE_DIR, "eegproj", "models", "scaler.pkl")

CHART_DIR = os.path.join(settings.BASE_DIR, "eegapp", "static", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

KNOWLEDGE_PATH = os.path.join(settings.BASE_DIR, "data", "knowledge")




import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = os.path.join(settings.BASE_DIR, "chroma_db")
os.makedirs(CHROMA_DIR, exist_ok=True)


def build_vector_db():
    """Loads documents and builds a persistent Chroma vector DB; returns retriever."""

    docs = []
    for file in os.listdir(KNOWLEDGE_PATH):
        path = os.path.join(KNOWLEDGE_PATH, file)
        if file.endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
        elif file.endswith(".txt"):
            docs.extend(TextLoader(path).load())

    splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    vectordb = Chroma(
        collection_name="eeg_knowledge",
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    # If DB empty → add chunks
    if vectordb._collection.count() == 0:
        vectordb.add_documents(chunks)

    return vectordb.as_retriever(search_kwargs={"k": 4})
try:
    RETRIEVER = build_vector_db()
    print("✔ ChromaDB loaded successfully")
except Exception as e:
    RETRIEVER = None
    print("⚠ Failed to build ChromaDB:", e)


def set_no_cache_headers(response):
    response["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0, private"
    response["Pragma"] = "no-cache"
    response["Expires"] = "0"
    return response


@never_cache
@never_cache
def emotion_predict(request):
    summary_html = None
    chart_paths = []
    error_msg = None   

    if request.method == "POST" and request.FILES.get("file"):
        try:
            df = pd.read_csv(request.FILES["file"])
        except Exception as e:
            error_msg = "Could not read the file. Please upload a valid CSV file."
        else:
            # ---- 1) Check required EEG columns ----
            expected_features = [f"f{i}" for i in range(42)]  # f0..f41
            missing = [c for c in expected_features if c not in df.columns]

            if missing:
                # Do NOT run model, just show a friendly message
                error_msg = (
                    "Invalid EEG dataset format. "
                    "Please upload a CSV that contains EEG feature columns "
                    "f0, f1, ..., f41 (one row per sample). "
                    "Optional columns: participant, trial, valence, arousal, dominance."
                )
            else:
                # ---- 2) Normal pipeline (unchanged) ----
                scaler = joblib.load(SCALER_PATH)
                model = EEGCNNLSTM()
                model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
                model.eval()

                # Drop only non-feature columns; keep all f0..f41
                X = df.drop(
                    columns=['participant', 'trial', 'valence', 'arousal', 'dominance'],
                    errors='ignore'
                ).values

                # Extra safety: features count must match scaler/model
                try:
                    X_scaled = scaler.transform(X)
                except Exception:
                    error_msg = (
                        "The uploaded CSV has a different number of feature columns "
                        "than expected by the model. "
                        "Ensure it contains exactly the EEG feature set used during training "
                        "(f0..f41 after preprocessing)."
                    )
                else:
                    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)

                    with torch.no_grad():
                        outputs = model(X_tensor)
                        preds = torch.argmax(outputs, dim=1).numpy()

                    emotion_map = {0: "Happy", 1: "Calm", 2: "Angry", 3: "Sad"}
                    df["Predicted Emotion"] = [emotion_map[p] for p in preds]

                    # cache first emotion for chatbot if needed
                    request.session["last_emotion"] = df["Predicted Emotion"].iloc[0]

                    if "participant" not in df.columns:
                        df["participant"] = 1

                    # participant-wise summary
                    summary_list = []
                    for pid, group in df.groupby("participant"):
                        total = len(group)
                        counts = group["Predicted Emotion"].value_counts()
                        summary_list.append({
                            "participant": pid,
                            "Happy": round((counts.get("Happy", 0) / total) * 100, 2),
                            "Calm": round((counts.get("Calm", 0) / total) * 100, 2),
                            "Angry": round((counts.get("Angry", 0) / total) * 100, 2),
                            "Sad": round((counts.get("Sad", 0) / total) * 100, 2),
                        })

                    summary_df = pd.DataFrame(summary_list)
                    summary_html = summary_df.to_html(index=False, classes="table table-bordered")

                    # create/save charts (static)
                    for row in summary_list:
                        pid = row["participant"]
                        emotions = ["Happy", "Calm", "Angry", "Sad"]
                        values = [row[e] for e in emotions]

                        plt.figure(figsize=(5, 4))
                        plt.bar(emotions, values)
                        plt.title(f"Emotion Distribution - Participant {pid}")
                        plt.ylabel("Percentage (%)")

                        chart_path = os.path.join(CHART_DIR, f"participant_{pid}.png")
                        plt.savefig(chart_path, bbox_inches="tight")
                        plt.close()

                        chart_paths.append(f"charts/participant_{pid}.png")

    resp = render(
        request,
        "emotion_upload.html",
        {
            "result_table": summary_html,
            "chart_paths": chart_paths,
            "error_msg": error_msg,   # <--- pass message to template
        },
    )
    return set_no_cache_headers(resp)


# -------------------- OLLAMA / LOCAL LLM --------------------
def run_ollama(prompt, model_name=LLM_MODEL, timeout=60):
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": model_name, "prompt": prompt, "stream": False},
            timeout=timeout
        )
        data = response.json()
        # Ollama structure can vary — return 'response' or join components
        if isinstance(data, dict) and "response" in data:
            return data["response"]
        # some Ollama endpoints return {"result": [{"content":"..."}], ...}
        if isinstance(data, dict) and "result" in data and isinstance(data["result"], list):
            texts = []
            for item in data["result"]:
                if isinstance(item, dict) and "content" in item:
                    texts.append(item["content"])
            return "\n".join(texts) if texts else str(data)
        return str(data)
    except requests.exceptions.Timeout:
        return "⚠ The model took too long to respond. Try a shorter question."
    except requests.exceptions.ConnectionError:
        return "⚠ Ollama is not running. Start it using: `ollama serve`"
    except Exception as e:
        return f"⚠ Ollama error: {str(e)}"


# -------------------- CHATBOT --------------------
@never_cache
def chatbot(request):
    if "chat_history" not in request.session:
        request.session["chat_history"] = []

    answer = None
    if request.method == "POST":
        question = request.POST.get("question", "").strip()
        if not question:
            return redirect("chatbot")

        chat_history = request.session.get("chat_history", [])
        chat_history.append({"sender": "user", "text": question})

        if RETRIEVER is None:
            context = "(Knowledge base not loaded)"
        else:
            try:
                docs = RETRIEVER.invoke(question)

            except Exception:
                try:
                    docs = RETRIEVER.invoke(question)
                except Exception:
                    docs = []

            context = "\n\n".join([d.page_content for d in docs])

        prompt = f"""You are an EEG and neuroscience expert. Use only the context below to answer clearly.

CONTEXT:
{context}

QUESTION:
{question}
"""
        answer = run_ollama(prompt)
        chat_history.append({"sender": "elixa", "text": answer})
        request.session["chat_history"] = chat_history

    resp = render(request, "chatbot.html", {
        "chat_history": request.session.get("chat_history", []),
        "answer": answer
    })
    return set_no_cache_headers(resp)


# -------------------- LANDING --------------------
@never_cache
def landing(request):
    resp = render(request, "landing.html")
    return set_no_cache_headers(resp)


# -------------------- CLEAR CHAT --------------------
@never_cache
def clear_chat(request):
    request.session.pop("chat_history", None)
    return HttpResponseRedirect("/chatbot/")
