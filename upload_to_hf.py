from huggingface_hub import HfApi
import os

api = HfApi()
token = os.getenv("HF_TOKEN")
repo_id = "kaavy123abd/speech-emotion-recognition"

files = [
    ("app.py", "app.py"),
    ("feature_extractor.py", "feature_extractor.py"),
    ("data_loader.py","data_loader.py"),
    ("model.py", "model.py"),
    ("frontend/index.html",  "frontend/index.html"),
    ("requirements.txt", "requirements.txt"),
    ("Dockerfile", "Dockerfile"),
    ("README.md", "README.md"),
]

for local, remote in files:
    print(f"Uploading {remote}...")
    api.upload_file(
        path_or_fileobj = local,
        path_in_repo = remote,
        repo_id = repo_id,
        repo_type = "space",
        token = token,
    )
    print(f"Done: {remote}")

print("\nAll files uploaded!")