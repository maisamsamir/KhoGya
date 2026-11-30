"""Download the AI model files at build time so the server starts quickly."""
from app.ai import embeddings
from app.config import AI_MODE

if __name__ == "__main__":
    print(f"AI_MODE={AI_MODE}: downloading models ...")
    embeddings.download_models()
    print("models ready")
