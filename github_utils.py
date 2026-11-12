import base64
from urllib.parse import quote

import requests


def upload_to_github(filename, content, token, repo, branch="main", folder="pdfs"):
    """Create or update a file in a GitHub repo via the Contents API. Returns the file URL."""
    url = f"https://api.github.com/repos/{repo}/contents/{folder}/{quote(filename)}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    existing = requests.get(url, headers=headers, params={"ref": branch}, timeout=30)
    payload = {
        "message": f"Add {filename} via PDF chatbot",
        "content": base64.b64encode(content).decode(),
        "branch": branch,
    }
    if existing.status_code == 200:
        payload["sha"] = existing.json()["sha"]  # needed to overwrite an existing file

    r = requests.put(url, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["content"]["html_url"]
