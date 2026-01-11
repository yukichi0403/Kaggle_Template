import os
import shutil
import kagglehub
import argparse
from pathlib import Path


# キャッシュディレクトリを/workspaceに移動
os.environ['KAGGLEHUB_CACHE'] = '/workspace/kaggle_cache'
os.makedirs('/workspace/kaggle_cache', exist_ok=True)

import os
import shutil
import kagglehub
from pathlib import Path

def download_dataset(handle: str, data_dir: Path, type="competition") -> None:
    """Downloads a dataset from Kaggle.

    Args:
        handle: The Kaggle dataset handle
        data_dir: Directory to move the downloaded files to
    """

    # kagglehubでのダウンロードを試みる
    try:
        if type == "competition":
            local_dir = kagglehub.dataset_download(handle)
        elif type == "dataset":
            local_dir = kagglehub.competition_download(handle)
        elif type == "model":
            local_dir = kagglehub.model_download(handle)
        else:
            raise ValueError(f"Unknown type: {type}")
        

        # ファイルを指定ディレクトリに移動
        print(f"Downloaded to {local_dir}, moving files...")
        os.system(f"cp -r {local_dir}/* {data_dir}/")
        print(f"Downloaded dataset {handle} and moved to {data_dir}")

        # ダウンロード元のキャッシュを削除（オプション）
        try:
            print(f"Removing temporary files from {local_dir}...")
            shutil.rmtree(local_dir)
            print(f"Successfully removed temporary files from {local_dir}")
        except Exception as e:
            print(f"Warning: Could not remove temporary files: {e}")

        return data_dir
    except Exception as e2:
        print(f"All download methods failed: {e2}")


def cleanup_cache():
    """キャッシュディレクトリを削除する関数"""
    cache_dirs = [
        '/workspace/kaggle_cache',
        '/root/.cache/kagglehub',
        '/tmp/kagglehub'
    ]
    
    for cache_dir in cache_dirs:
        if os.path.exists(cache_dir):
            try:
                print(f"Removing cache directory: {cache_dir}")
                shutil.rmtree(cache_dir)
                print(f"Successfully removed {cache_dir}")
            except Exception as e:
                print(f"Warning: Could not remove {cache_dir}: {e}")

def main(base_dir: Path, handles: list = None, type: str = "competition"):
    # ディレクトリ構造を作成
    INPUT_DIR = f"{base_dir}/input"
    
    os.makedirs(INPUT_DIR, exist_ok=True)

    # キャッシュフォルダのクリーンアップ（初期化時）
    print("Cleaning up initial cache directory...")
    os.system("rm -rf /root/.cache/kagglehub/*")

    # デフォルトのハンドル（指定されていない場合）
    if handles is None:
        handles = ["birdclef-2025"]
    
    # データセットをダウンロード
    for i, handle in enumerate(handles):
        print(f"Downloading dataset {i+1}/{len(handles)}: {handle}")
        download_dataset(handle, INPUT_DIR, type)
        print(f"Successfully downloaded {handle}")
    
    # すべてのダウンロードが完了した後にキャッシュをクリーンアップ
    print("All downloads completed. Cleaning up cache directories...")
    cleanup_cache()
    print("Cache cleanup completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Kaggle datasets")
    parser.add_argument("--base-dir", type=str, default="/workspace", 
                       help="Base directory for downloads (default: /workspace)")
    parser.add_argument("--handles", nargs="+", 
                       help="Kaggle dataset handles to download (e.g., --handles birdclef-2025 titanic)")
    parser.add_argument("--no-cleanup", action="store_true", 
                       help="Skip cache cleanup after download")
    parser.add_argument("--type", type=str, default="competition",
                       help="Type of dataset to download (default: competition)")
    args = parser.parse_args()
    
    # ハンドルが指定されていない場合はデフォルトを使用
    handles = args.handles if args.handles else None
    
    main(Path(args.base_dir), handles, args.type)