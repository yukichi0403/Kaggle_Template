import kagglehub
import shutil
import os
import argparse

def download_and_save_model(bundle: str, base_dir: str):
    """
    KaggleHubからモデルをダウンロードして指定ディレクトリに保存する関数。
    
    Args:
        model_path (str): kagglehub のモデルパス (例: "qwen-lm/qwen-3/transformers/8b")
        save_dir (str): 保存先ディレクトリのパス
    """

    save_to=bundle.replace("/","_")
    save_path = os.path.join(os.path.join(base_dir, "models"), save_to)
    os.makedirs(save_path, exist_ok=True)

    # モデルをダウンロード（tempディレクトリに保存される）
    temp_path = kagglehub.model_download(bundle)
    print(f"Downloaded model to: {temp_path}")
    
    # 保存先ディレクトリを作成（存在すれば上書き）
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    shutil.copytree(temp_path, save_path)
    
    print(f"✅ Model saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download model from KaggleHub and save to directory")
    parser.add_argument("bundle", type=str, help="KaggleHub model path (e.g. 'qwen-lm/qwen-3/transformers/8b')")
    parser.add_argument("base_dir", type=str, help="Destination directory to save model (e.g. './workspace')")
    args = parser.parse_args()

    download_and_save_model(args.bundle, args.base_dir)