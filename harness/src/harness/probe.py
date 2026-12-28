"""Fast single-call environment probing for Harbor task containers."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from harbor.environments.base import BaseEnvironment

from .helpers_bundle import (
    KIT_HELPERS_CONTAINER_PATH,
    KIT_HELPERS_SOURCE,
    KIT_HELPERS_SUMMARY,
)

GuiMode = Literal["none", "gui_desktop", "gui_x11"]

PROBE_TIMEOUT_SEC = 20
MAX_APP_ENTRIES = 60
MAX_SUMMARY_CHARS = 2_800
MAX_SUBDIR_CHILDREN_SHOWN = 10
MAX_READONLY_HASH_FILES_PER_DIR = 500
READONLY_SNAPSHOT_DIRS: tuple[str, ...] = (
    "/app/files",
    "/app/logs",
    "/app/du_lieu_cu",
    "/app/chia_se",
)

SESSION_COOKIE_WARNING = (
    'Auth cookie in /app/.session: pass -H "Cookie: $(cat /app/.session)" or '
    '-b "$(cat /app/.session)" (NEVER -b /app/.session — curl treats a file path '
    "as Netscape jar and sends no cookie!)"
)

CLI_TOOLS_TO_CHECK: tuple[str, ...] = (
    "python3",
    "pdftotext",
    "pdftoppm",
    "pdfinfo",
    "qpdf",
    "tesseract",
    "libreoffice",
    "soffice",
    "xdotool",
    "wmctrl",
    "xwininfo",
    "import",
    "scrot",
    "xclip",
    "xsel",
    "unzip",
    "tar",
    "curl",
    "sqlite3",
    "jq",
)

PY_PACKAGES_TO_CHECK: tuple[str, ...] = (
    "openpyxl",
    "bs4",
    "PIL",
    "pypdf",
    "pdfplumber",
    "fitz",
    "docx",
    "lxml",
    "pandas",
    "xlrd",
    "requests",
    "yaml",
    "toml",
    "cryptography",
    "chardet",
)


@dataclass
class EnvProbe:
    """Summary of the container environment gathered before turn 0."""

    gui_mode: GuiMode
    has_session_cookie: bool
    has_gui_token: bool
    app_tree: str
    available_tools: list[str]
    summary_text: str
    readonly_snapshot: dict[str, str] = field(default_factory=dict)
    numbered_series: dict[str, list[str]] = field(default_factory=dict)
    helpers_path: str = ""


_EMPTY_PROBE = EnvProbe(
    gui_mode="none",
    has_session_cookie=False,
    has_gui_token=False,
    app_tree="",
    available_tools=[],
    summary_text="",
)

_PROBE_SCRIPT = (
    "mkdir -p /tmp/work 2>/dev/null || true; "
    "has_token=0; [ -f /app/.gui_token ] && has_token=1; "
    "has_session=0; [ -f /app/.session ] && has_session=1; "
    "has_x11=0; "
    "if [ -S /tmp/.X11-unix/X99 ] || [ -e /tmp/.X11-unix/X99 ]; then has_x11=1; "
    "elif pgrep -f '[X]vfb' >/dev/null 2>&1; then has_x11=1; fi; "
    "tools=''; "
    "for t in " + " ".join(CLI_TOOLS_TO_CHECK) + "; do "
    "  command -v \"$t\" >/dev/null 2>&1 && tools=\"${tools}${t},\"; "
    "done; "
    "HAS_TOKEN=$has_token HAS_SESSION=$has_session HAS_X11=$has_x11 CLI_TOOLS=\"$tools\" "
    "python3 - <<'PY'\n"
    "import hashlib, importlib.util, json, os, re\n"
    "has_token = os.environ.get('HAS_TOKEN') == '1'\n"
    "has_session = os.environ.get('HAS_SESSION') == '1'\n"
    "has_x11 = os.environ.get('HAS_X11') == '1'\n"
    "gui_mode = 'gui_desktop' if has_token else ('gui_x11' if has_x11 else 'none')\n"
    "cli_tools = [t for t in os.environ.get('CLI_TOOLS', '').split(',') if t]\n"
    "py_pkgs = [\n"
    + "".join(f"    {pkg!r},\n" for pkg in PY_PACKAGES_TO_CHECK)
    + "]\n"
    "avail_py = []\n"
    "for pkg in py_pkgs:\n"
    "    try:\n"
    "        if importlib.util.find_spec(pkg) is not None:\n"
    "            avail_py.append(f'py:{pkg}')\n"
    "    except Exception:\n"
    "        pass\n"
    "entries = []\n"
    "root = '/app'\n"
    "skip_dirs = {'.git', 'node_modules', '__pycache__', '.venv', 'venv'}\n"
    "def summarize_dir(dir_path):\n"
    "    total = 0\n"
    "    capped = False\n"
    "    exts = {}\n"
    "    for cur, dirs, files in os.walk(dir_path):\n"
    "        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)\n"
    "        for fn in files:\n"
    "            total += 1\n"
    "            ext = os.path.splitext(fn)[1].lower() or '(no ext)'\n"
    "            exts[ext] = exts.get(ext, 0) + 1\n"
    "            if total >= 2000:\n"
    "                capped = True\n"
    "                break\n"
    "        if capped:\n"
    "            break\n"
    "    count_label = f'{total}+' if capped else str(total)\n"
    "    noun = 'file' if total == 1 and not capped else 'files'\n"
    "    if total == 0:\n"
    "        return f'{dir_path}/ (0 files)'\n"
    "    ranked = sorted(exts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
    "    parts = [f'{cnt} {ext}' for ext, cnt in ranked[:6]]\n"
    "    if len(ranked) > 6:\n"
    "        parts.append(f'+{len(ranked) - 6} other')\n"
    "    return f\"{dir_path}/ ({count_label} {noun}: {', '.join(parts)})\"\n"
    "if os.path.isdir(root):\n"
    "    try:\n"
    "        for name in sorted(os.listdir(root)):\n"
    "            p = os.path.join(root, name)\n"
    "            try:\n"
    "                if os.path.isdir(p) and not os.path.islink(p):\n"
    "                    entries.append(summarize_dir(p))\n"
    "                    subs = sorted(os.listdir(p))\n"
    f"                    for sub in subs[:{MAX_SUBDIR_CHILDREN_SHOWN}]:\n"
    "                        sp = os.path.join(p, sub)\n"
    "                        try:\n"
    "                            if os.path.isdir(sp) and not os.path.islink(sp):\n"
    "                                entries.append(f'{sp}/')\n"
    "                            else:\n"
    "                                sz = os.path.getsize(sp)\n"
    "                                entries.append(f'{sp} ({sz}B)')\n"
    "                        except OSError:\n"
    "                            entries.append(sp)\n"
    f"                    if len(subs) > {MAX_SUBDIR_CHILDREN_SHOWN}:\n"
    f"                        entries.append(f'{{p}}/... (+{{len(subs) - {MAX_SUBDIR_CHILDREN_SHOWN}}} more)')\n"
    "                else:\n"
    "                    sz = os.path.getsize(p)\n"
    "                    entries.append(f'{p} ({sz}B)')\n"
    "            except OSError:\n"
    "                entries.append(p)\n"
    "    except OSError:\n"
    "        pass\n"
    f"truncated = max(0, len(entries) - {MAX_APP_ENTRIES})\n"
    f"entries = entries[:{MAX_APP_ENTRIES}]\n"
    "if truncated:\n"
    "    entries.append(f'... (+{truncated} more)')\n"
    "\n"
    "readonly_dirs = [\n"
    + "".join(f"    {d!r},\n" for d in READONLY_SNAPSHOT_DIRS)
    + "]\n"
    "readonly_snapshot = {}\n"
    "series_groups = {}\n"
    "series_re = re.compile(r'^(.+?[_-])(\\d{1,4})(\\.[A-Za-z0-9]+)$')\n"
    f"max_per_dir = {MAX_READONLY_HASH_FILES_PER_DIR}\n"
    "def sha256_file(fp):\n"
    "    h = hashlib.sha256()\n"
    "    with open(fp, 'rb') as f:\n"
    "        for chunk in iter(lambda: f.read(65536), b''):\n"
    "            h.update(chunk)\n"
    "    return h.hexdigest()\n"
    "for rdir in readonly_dirs:\n"
    "    if not os.path.isdir(rdir):\n"
    "        continue\n"
    "    cnt = 0\n"
    "    for cur, dirs, files in os.walk(rdir):\n"
    "        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)\n"
    "        for fn in sorted(files):\n"
    "            fp = os.path.join(cur, fn)\n"
    "            if not os.path.isfile(fp) or os.path.islink(fp):\n"
    "                continue\n"
    "            if cnt < max_per_dir:\n"
    "                try:\n"
    "                    readonly_snapshot[fp] = sha256_file(fp)\n"
    "                except OSError:\n"
    "                    pass\n"
    "                cnt += 1\n"
    "            m = series_re.match(fn)\n"
    "            if m:\n"
    "                pat = os.path.join(cur, m.group(1) + '*' + m.group(3))\n"
    "                series_groups.setdefault(pat, []).append(fp)\n"
    "numbered_series = {\n"
    "    pat: sorted(paths)\n"
    "    for pat, paths in sorted(series_groups.items())\n"
    "    if len(paths) >= 3\n"
    "}\n"
    "print(json.dumps({\n"
    "    'gui_mode': gui_mode,\n"
    "    'has_session_cookie': has_session,\n"
    "    'has_gui_token': has_token,\n"
    "    'entries': entries,\n"
    "    'available_tools': cli_tools + avail_py,\n"
    "    'readonly_snapshot': readonly_snapshot,\n"
    "    'numbered_series': numbered_series,\n"
    "}))\n"
    "PY"
)


def _format_summary(
    gui_mode: GuiMode,
    has_session_cookie: bool,
    has_gui_token: bool,
    app_tree: str,
    available_tools: list[str],
    *,
    helpers_path: str = "",
    numbered_series: dict[str, list[str]] | None = None,
) -> str:
    """Build a concise <= MAX_SUMMARY_CHARS environment summary for the prompt."""
    lines = [
        "[Environment Probe]",
        f"gui_mode: {gui_mode} | session_cookie: {'yes' if has_session_cookie else 'no'} | gui_token: {'yes' if has_gui_token else 'no'}",
    ]
    if has_session_cookie:
        lines.append(SESSION_COOKIE_WARNING)
    if gui_mode == "gui_desktop":
        lines.append(
            "gui_policy: SCREEN-ONLY via gui_screenshot/gui_act (HTTP desktop); NEVER curl or query backend APIs/DBs."
        )
    elif gui_mode == "gui_x11":
        lines.append(
            "gui_policy: SCREEN-ONLY via gui_screenshot/gui_act (X11 DISPLAY=:99); NEVER query backend APIs/DBs."
        )
    if helpers_path:
        lines.append(f"helpers: {KIT_HELPERS_SUMMARY}")
    if numbered_series:
        series_parts = [f"{pat} ({len(paths)} files)" for pat, paths in sorted(numbered_series.items())[:6]]
        lines.append(
            f"numbered_series: {', '.join(series_parts)} — inspect ALL files in each relevant series!"
        )
    if available_tools:
        cli = [t for t in available_tools if not t.startswith("py:")]
        py = [t[3:] for t in available_tools if t.startswith("py:")]
        cli_set = set(cli)
        py_set = set(py)
        missing_cli = [t for t in CLI_TOOLS_TO_CHECK if t not in cli_set]
        missing_py = [t for t in PY_PACKAGES_TO_CHECK if t not in py_set]
        if cli:
            lines.append(f"cli_tools: {', '.join(cli)}")
        if missing_cli:
            lines.append(f"missing_cli: {', '.join(missing_cli)}")
        if py:
            lines.append(f"py_pkgs: {', '.join(py)}")
        if missing_py:
            lines.append(f"missing_py: {', '.join(missing_py)}")

    header = "\n".join(lines)
    if app_tree:
        prefix = f"{header}\n/app:\n"
        budget = MAX_SUMMARY_CHARS - len(prefix)
        if budget > 40:
            if len(app_tree) > budget:
                app_block = app_tree[: budget - 16].rstrip() + "\n... (truncated)"
            else:
                app_block = app_tree
            text = prefix + app_block
        else:
            text = header[:MAX_SUMMARY_CHARS]
    else:
        text = header

    if len(text) > MAX_SUMMARY_CHARS:
        text = text[: MAX_SUMMARY_CHARS - 3].rstrip() + "..."
    return text


async def _deploy_helpers_bundle(environment: BaseEnvironment) -> str:
    """Upload pure-stdlib kit_helpers.py to /tmp/work/kit_helpers.py. Never raises."""
    if not hasattr(environment, "upload_file"):
        return ""
    fd, tmp_name = tempfile.mkstemp(prefix="vnpt_kit_helpers_", suffix=".py")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(KIT_HELPERS_SOURCE)
        await environment.upload_file(source_path=tmp_path, target_path=KIT_HELPERS_CONTAINER_PATH)
        return KIT_HELPERS_CONTAINER_PATH
    except Exception:
        return ""
    finally:
        tmp_path.unlink(missing_ok=True)


async def probe_environment(environment: BaseEnvironment) -> EnvProbe:
    """Probe the container once via environment.exec and deploy stdlib helpers. Never raises."""
    try:
        res = await environment.exec(command=_PROBE_SCRIPT, timeout_sec=PROBE_TIMEOUT_SEC)
        stdout = (res.stdout or "").strip()
        if not stdout:
            return _EMPTY_PROBE

        # Parse the last JSON line in case of any stray shell banner.
        raw_line = stdout.splitlines()[-1].strip()
        data = json.loads(raw_line)
        if not isinstance(data, dict):
            return _EMPTY_PROBE

        helpers_path = await _deploy_helpers_bundle(environment)

        raw_gui = data.get("gui_mode", "none")
        gui_mode: GuiMode = raw_gui if raw_gui in ("none", "gui_desktop", "gui_x11") else "none"
        has_session = bool(data.get("has_session_cookie", False))
        has_token = bool(data.get("has_gui_token", False))
        raw_entries = data.get("entries")
        if isinstance(raw_entries, list):
            entries = [str(e) for e in raw_entries[: MAX_APP_ENTRIES + 1]]
            app_tree = "\n".join(entries)
        elif isinstance(data.get("app_tree"), str):
            app_tree = data["app_tree"]
        else:
            app_tree = ""
        raw_tools = data.get("available_tools")
        available_tools = [str(t) for t in raw_tools] if isinstance(raw_tools, list) else []

        raw_snap = data.get("readonly_snapshot")
        readonly_snapshot: dict[str, str] = {}
        if isinstance(raw_snap, dict):
            readonly_snapshot = {str(k): str(v) for k, v in raw_snap.items()}

        raw_series = data.get("numbered_series")
        numbered_series: dict[str, list[str]] = {}
        if isinstance(raw_series, dict):
            for pat, plist in raw_series.items():
                if isinstance(plist, list):
                    numbered_series[str(pat)] = [str(x) for x in plist]

        summary_text = _format_summary(
            gui_mode=gui_mode,
            has_session_cookie=has_session,
            has_gui_token=has_token,
            app_tree=app_tree,
            available_tools=available_tools,
            helpers_path=helpers_path,
            numbered_series=numbered_series,
        )
        return EnvProbe(
            gui_mode=gui_mode,
            has_session_cookie=has_session,
            has_gui_token=has_token,
            app_tree=app_tree,
            available_tools=available_tools,
            summary_text=summary_text,
            readonly_snapshot=readonly_snapshot,
            numbered_series=numbered_series,
            helpers_path=helpers_path,
        )
    except Exception:
        return _EMPTY_PROBE
