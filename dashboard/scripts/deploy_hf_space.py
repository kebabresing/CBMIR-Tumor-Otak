"""Deploy prebuilt `dashboard/hf_space/` bundle to a Hugging Face Static Space."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi, login


def main() -> int:
    space_id = sys.argv[1] if len(sys.argv) > 1 else "rt5080s/neuroretrieve"
    repo_root = Path(__file__).resolve().parent.parent.parent
    hf_dir = repo_root / "dashboard" / "hf_space"

    print(f"=== Deploy NeuroRetrieve Static Space ke Hugging Face ({space_id}) ===", flush=True)

    if not (hf_dir / "index.html").exists() or not (hf_dir / "static-data" / "meta.json").exists():
        print("Error: Bundle dashboard/hf_space belum lengkap!", file=sys.stderr)
        return 1

    api = HfApi()
    try:
        user_info = api.whoami()
        print(f"Login aktif sebagai: {user_info.get('name', 'unknown')}", flush=True)
    except Exception:
        print("Token Hugging Face belum ada atau tidak valid.", flush=True)
        print("Buat / salin Write Token dari https://huggingface.co/settings/tokens lalu tempel di bawah ini:", flush=True)
        login(add_to_git_credential=True, new_session=True)
        api = HfApi()
        user_info = api.whoami()
        print(f"Berhasil login sebagai: {user_info.get('name', 'unknown')}", flush=True)

    if not api.repo_exists(repo_id=space_id, repo_type="space"):
        print(f"Membuat Static Space baru: {space_id}...", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", exist_ok=True)
    else:
        print(f"Space '{space_id}' terdeteksi — melanjutkan upload ke Space Static yang ada...", flush=True)

    print("Mengunggah folder dashboard/hf_space/ (~34 MB, mohon tunggu)...", flush=True)
    commit_url = api.upload_folder(
        folder_path=str(hf_dir),
        repo_id=space_id,
        repo_type="space",
        commit_message="Deploy NeuroRetrieve Static Dashboard",
    )
    print(f"Commit URL: {commit_url}", flush=True)

    if "/" in space_id:
        owner, name = space_id.split("/", 1)
        print(f"\nSelesai! Halaman Space: https://huggingface.co/spaces/{owner}/{name}")
        print(f"Direct App URL: https://{owner.lower()}-{name.lower()}.static.hf.space")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
