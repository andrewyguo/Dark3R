import os
import yaml
import requests
import zipfile
import shutil
import argparse
from pathlib import Path
from tqdm import tqdm


def load_yaml(path):
    """Loads a YAML file from a local path."""
    if not os.path.exists(path):
        print(f"[Error] File not found: {path}")
        return None
    with open(path, "r") as f:
        return yaml.safe_load(f)


def download_file(url, dest_path, force_overwrite):
    """
    Downloads file to dest_path with resume support via .part files.
    """
    if dest_path.exists():
        if not force_overwrite:
            print(f"    [Skip] Zip exists: {dest_path.name}")
            return True
        else:
            print(f"    [Info] Overwriting existing file: {dest_path.name}")
            dest_path.unlink()

    # Create directory if needed
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    try:
        r = requests.get(url, stream=True)
        r.raise_for_status()
        total_size = int(r.headers.get("content-length", 0))

        with open(temp_path, "wb") as f, tqdm(
            desc=f"    Downloading {dest_path.name}",
            total=total_size,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
            leave=False,
        ) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                size = f.write(chunk)
                bar.update(size)

        temp_path.rename(dest_path)
        return True

    except Exception as e:
        print(f"    [!] Download Failed: {e}")
        if temp_path.exists():
            temp_path.unlink()
        return False


def extract_iso_file(zip_path, extract_root, force_overwrite):
    """
    Specific extraction logic for Scene/ISO zips.
    Extracts into: extract_root / scene_name / iso_name /
    """
    scene_name = zip_path.parent.parent.name
    iso_name = zip_path.parent.name

    target_dir = extract_root / scene_name / iso_name
    target_dir.mkdir(parents=True, exist_ok=True)

    # Check if already extracted (simple check based on zip stem)
    expected_content_dir = target_dir / zip_path.stem
    if expected_content_dir.exists() and any(expected_content_dir.iterdir()):
        if not force_overwrite:
            print(f"    [Skip] Already extracted: {expected_content_dir.name}")
            return

    print(f"    [Unzip] Extracting to {target_dir}...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
    except zipfile.BadZipFile:
        print(f"    [!] Error: Zip file is corrupted.")


def extract_simple(zip_path, extract_root, force_overwrite):
    """
    Simple extraction for global files (like colmap_long_exposure).
    Extracts directly to extract_root.
    """
    print(f"    [Unzip] Extracting {zip_path.name}...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)
    except zipfile.BadZipFile:
        print(f"    [!] Error: Zip file is corrupted.")


def main():
    parser = argparse.ArgumentParser(description="Download and Extract Dark3R Dataset")
    parser.add_argument(
        "config", default="config.yaml", help="Path to the configuration YAML file."
    )
    args = parser.parse_args()

    # 1. Load Config
    print(f"Loading config from: {args.config}")
    cfg = load_yaml(args.config)
    if not cfg:
        return

    links_path = cfg["dataset_links"]
    links_db = load_yaml(links_path)
    if not links_db:
        return

    # 2. Setup Paths
    force_overwrite = cfg.get("force_overwrite", False)
    keep_zips = cfg.get("keep_zips", False)
    zip_folder_path = cfg.get("zip_folder_path", None)

    if zip_folder_path:
        zip_root = Path(zip_folder_path).resolve()
        unzip_root = Path(cfg["unzip_folder_path"]).resolve()

        print(f"--- Dark3R Downloader ---")
        print(f"Zips:   {zip_root}")
        print(f"Data:   {unzip_root}")
        print("-" * 50)

        # 3. Process Standard Dataset 
        to_download = cfg.get("to_download", {})

        for scene, exposures in to_download.items():
            if scene not in links_db:
                print(f"[Warning] Scene '{scene}' not found in links. Skipping.")
                continue

            print(f"\nProcessing Scene: {scene}")

            for iso, resolutions in exposures.items():
                if iso not in links_db[scene]:
                    print(f"  [Warning] Exposure '{iso}' not found. Skipping.")
                    continue

                print(f"  Exposure: {iso}")

                for res in resolutions:
                    if res not in links_db[scene][iso]:
                        print(f"    [Warning] Resolution '{res}' not found. Skipping.")
                        continue

                    url = links_db[scene][iso][res]
                    local_zip_path = zip_root / scene / iso / f"{res}.zip"

                    if download_file(url, local_zip_path, force_overwrite):
                        extract_iso_file(local_zip_path, unzip_root, force_overwrite)
                        if not keep_zips and local_zip_path.exists():
                            local_zip_path.unlink()

        # 4. Process Extra Files
        extra_files = {
            "download_poses": "colmap_poses_only",
            "download_colmap_full": "colmap_full",
            "download_canonical_depth": "canonical_depth",
            "download_synthetic": "synthetic_dataset",
        }

        for key, name in extra_files.items():
            if cfg.get(key, False):
                print(f"\nProcessing {name}...")
                url = links_db.get(name)
                if not url:
                    print(f"  [Error] '{name}' link missing from dataset_links.yaml")
                    continue

                local_zip = zip_root / f"{name}.zip"
                if download_file(url, local_zip, force_overwrite):
                    extract_simple(local_zip, unzip_root, force_overwrite)
                    if not keep_zips and local_zip.exists():
                        local_zip.unlink()

    # 5. Process Pretrained Weights / Checkpoints
    if cfg.get("download_weights", False):
        print(f"\nProcessing pretrained weights...")
        checkpoints_path = Path(cfg.get("checkpoints_path", "checkpoints")).resolve()
        url = links_db.get("pretrained_weights")
        if not url:
            print("  [Error] 'pretrained_weights' link missing from dataset_links.yaml")
        else:
            local_zip = checkpoints_path / "pretrained_weights.zip"
            if download_file(url, local_zip, force_overwrite):
                extract_simple(local_zip, checkpoints_path, force_overwrite)
                if not keep_zips and local_zip.exists():
                    local_zip.unlink()

    print("\n" + "-" * 50)
    print("Batch Processing Complete.")

if __name__ == "__main__":
    main()
