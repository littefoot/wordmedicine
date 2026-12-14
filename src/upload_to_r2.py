r"""
src/upload_to_r2.py
===================

High-Level Intent:
------------------
Uploads large model files (>300 MiB, such as MedGemma 2 E4B at 4.37 GiB or
Gemma 3 1B at ~529 MB) to your Cloudflare R2 bucket (`worldmedicine-models`)
using R2's S3-compatible Multipart Upload API (supports files up to 5 TB).

Setup (One-Time):
-----------------
1. In Cloudflare Dashboard -> R2 Object Storage -> "Manage R2 API Tokens"
   -> "Create API token" -> Permissions: "Object Read & Write" scoped to
   `worldmedicine-models`.
2. Set the two environment variables in PowerShell:
     $env:R2_ACCESS_KEY_ID = "<your-access-key-id>"
     $env:R2_SECRET_ACCESS_KEY = "<your-secret-access-key>"
3. Run:
     python src/upload_to_r2.py "C:\Projects\medgemma-local\models\medgemma-2-e4b-it.litertlm" medgemma-2-e4b-it.litertlm
"""

import os
import sys
import time
from pathlib import Path

import boto3
from botocore.config import Config
from boto3.s3.transfer import TransferConfig

ACCOUNT_ID = "2d693f4d9c230999b85824a5d3d11024"
BUCKET_NAME = "worldmedicine-models"
ENDPOINT_URL = f"https://{ACCOUNT_ID}.r2.cloudflarestorage.com"
PUBLIC_BASE = "https://pub-28c725c7784f4dea961b882a1bb63968.r2.dev"


def upload_file(local_path: Path, remote_key: str) -> None:
    """Streams a local file to Cloudflare R2 using 64 MB multipart chunks with live progress."""
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not access_key or not secret_key:
        print("ERROR: Set R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY environment variables first.")
        sys.exit(1)

    if not local_path.exists():
        print(f"ERROR: Local file not found: {local_path}")
        sys.exit(1)

    total_bytes = local_path.stat().st_size
    uploaded = {"bytes": 0}
    t0 = time.perf_counter()

    def on_progress(chunk_bytes: int) -> None:
        uploaded["bytes"] += chunk_bytes
        pct = (uploaded["bytes"] / total_bytes) * 100
        mb_done = uploaded["bytes"] / (1024 * 1024)
        mb_tot = total_bytes / (1024 * 1024)
        elapsed = max(time.perf_counter() - t0, 0.1)
        mbps = mb_done / elapsed
        print(f"\r  Uploading {remote_key}: {pct:5.1f}% ({mb_done:,.0f} / {mb_tot:,.0f} MB @ {mbps:.1f} MB/s)", end="", flush=True)

    # Sanity-check R2 S3 key lengths (prevents pasting the Cloudflare API Token instead of S3 Access Key ID/Secret)
    if len(access_key) != 32 or len(secret_key) != 64:
        print(
            f"WARNING: R2 S3 Access Key ID is normally 32 chars (got {len(access_key)}) and "
            f"Secret Access Key is normally 64 chars (got {len(secret_key)}).\n"
            "Make sure you copied 'Access Key ID' and 'Secret Access Key' (NOT the top 'Token value')."
        )

    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )

    # Quick permission check before starting a 4+ GB upload
    try:
        resp = s3.list_objects_v2(Bucket=BUCKET_NAME, MaxKeys=5)
        existing = [o["Key"] for o in resp.get("Contents", [])]
        print(f"Bucket read OK! Existing objects: {existing}")
    except Exception as exc:
        print(f"Bucket read FAILED ({exc}) — check that your Access Key ID, Secret Access Key, and bucket scope ('worldmedicine-models') match.")
        sys.exit(1)

    config = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=4,
    )

    print(f"Starting multipart upload -> s3://{BUCKET_NAME}/{remote_key} ...")
    s3.upload_file(
        str(local_path),
        BUCKET_NAME,
        remote_key,
        ExtraArgs={"ContentType": "application/octet-stream"},
        Config=config,
        Callback=on_progress,
    )
    print(f"\nDone! Public URL: {PUBLIC_BASE}/{remote_key}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python src/upload_to_r2.py <local_file_path> <remote_object_key>")
        sys.exit(1)
    upload_file(Path(sys.argv[1]), sys.argv[2])
