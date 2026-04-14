from huggingface_hub import HfApi
import os
api = HfApi()
token = os.getenv("HF_TOKEN")
repo_id = "kaavy123abd/speech-emotion-recognition"

print("Uploading checkpoint")
api.upload_file(
    path_or_fileobj = "checkpoints/best_model_finetune.pt",
    path_in_repo = "checkpoints/best_model_finetune.pt",
    repo_id = repo_id,
    repo_type = "space",
    token = token,
)
print("Checkpoint uploaded!")