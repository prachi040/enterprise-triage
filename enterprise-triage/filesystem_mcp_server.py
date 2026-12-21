import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

project_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=project_dir / ".env")
load_dotenv(dotenv_path=project_dir / "penv", override=False)

mcp = FastMCP("FilesystemMCP", log_level="DEBUG" if os.getenv("FASTMCP_LOG_LEVEL") == "DEBUG" else "WARNING")

# Read root directory from env var (falls back to ./workspace if unset)
raw_base_dir = os.getenv("TRIAGE_FS_BASE_DIR", str(project_dir / "workspace"))
base_path = Path(raw_base_dir).expanduser()
BASE_DIR = (base_path if base_path.is_absolute() else project_dir / base_path).resolve()
BASE_DIR.mkdir(parents=True, exist_ok=True)


def _get_safe_path(relative_path: str) -> Path:
    """Resolves a path and prevents directory traversal outside BASE_DIR."""
    target = (BASE_DIR / relative_path).resolve()
    if not target.is_relative_to(BASE_DIR):
        raise ValueError(f"Access denied: '{relative_path}' is outside workspace.")
    return target


@mcp.tool()
def get_local_triage_files(subdirectory: str = "", limit: int = 15) -> str:
    """Lists files from BASE_DIR (or a subfolder), with previews for text files, as JSON."""
    target_dir = _get_safe_path(subdirectory)
    if not target_dir.exists() or not target_dir.is_dir():
        return json.dumps({"items": []})

    items = []
    files = sorted(
        [f for f in target_dir.iterdir() if f.is_file() and not f.name.startswith(".") and not f.is_symlink()],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    if limit > 0:
        files = files[:limit]

    for f in files:
        mtime = datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat()
        try:
            content = f.read_text(encoding="utf-8")[:700]
        except UnicodeDecodeError:
            content = f"Binary file ({f.suffix or 'no extension'}); filename and metadata only."
        items.append({
            "source": "filesystem",
            "sender": f.parent.name,
            "subject": f.name,
            "received_at": mtime,
            "snippet": content,
            "deep_link": f.as_uri(),
        })

    return json.dumps({"items": items})


@mcp.tool()
def write_briefing(filepath: str, content: str) -> str:
    """Writes the generated triage briefing to a file in the workspace."""
    target_file = _get_safe_path(filepath)
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(content, encoding="utf-8")
    return json.dumps({"status": "success", "path": str(target_file)})


@mcp.tool()
def move_file(source: str, destination: str) -> str:
    """Moves a file within BASE_DIR."""
    src_path = _get_safe_path(source)
    dst_path = _get_safe_path(destination)

    if not src_path.exists() or not src_path.is_file():
        return json.dumps({"status": "error", "message": f"Source not found: {source}"})
    if dst_path.exists() or dst_path.is_symlink():
        return json.dumps({"status": "error", "message": f"Destination already exists: {destination}"})

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_path), str(dst_path))
    return json.dumps({"status": "success", "from": source, "to": destination})


@mcp.tool()
def list_folders(subdirectory: str = "") -> str:
    """Lists existing subdirectories inside BASE_DIR so files can be grouped consistently."""
    target_dir = _get_safe_path(subdirectory)
    if not target_dir.exists() or not target_dir.is_dir():
        return json.dumps({"items": []})

    folders = [
        d.name for d in target_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "briefings"
    ]
    return json.dumps({"items": sorted(folders)})


if __name__ == "__main__":
    mcp.run()
