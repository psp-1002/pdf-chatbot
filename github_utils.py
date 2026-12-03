"""github_utils.py - upload one file to a GitHub repo through the REST API."""
import base64
from pathlib import Path
from urllib.parse import quote

import requests

API = "https://api.github.com"


def upload_to_github(path, repo, token, branch="main", folder="pdfs"):
    """Create or update `folder/<filename>` in `repo`. Returns the file's GitHub URL."""
    path = Path(path)
    url = f"{API}/repos/{repo}/contents/{folder}/{quote(path.name)}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

    # If the file already exists, GitHub needs its sha (version fingerprint) to overwrite it
    sha = None
    r = requests.get(url, headers=headers, params={"ref": branch}, timeout=30)
    if r.status_code == 200:
        sha = r.json().get("sha")

    payload = {
        "message": f"Add {path.name}",
        "content": base64.b64encode(path.read_bytes()).decode(),  # JSON can't carry raw bytes
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    r = requests.put(url, headers=headers, json=payload, timeout=120)
    r.raise_for_status()  # turn HTTP errors into Python exceptions
    return r.json()["content"]["html_url"]
