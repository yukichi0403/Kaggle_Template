import argparse
from pathlib import Path
import kagglehub
from kagglehub.config import get_kaggle_credentials

credentials = get_kaggle_credentials()
print(credentials)


def main(model_upload_path: str, model_path: str):
    kagglehub.model_upload(f'{credentials.username}/{model_upload_path}', model_path, 'Apache 2.0')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload models to Kaggle")
    parser.add_argument("--model-upload-path", type=str, required=True,
                       help="Model upload path on Kaggle")
    parser.add_argument("--model-path", type=str, required=True,
                       help="Local path to the model to upload")
    
    args = parser.parse_args()
    
    main(args.model_upload_path, args.model_path)