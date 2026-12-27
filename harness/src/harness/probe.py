"""Fast single-call environment probing for Harbor task containers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from harbor.environments.base import BaseEnvironment

GuiMode = Literal["none", "gui_desktop", "gui_x11"]

PROBE_TIMEOUT_SEC = 15
MAX_APP_ENTRIES = 60
MAX_SUMMARY_CHARS = 2_000
MAX_SUBDIR_CHILDREN_SHOWN = 10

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


_EMPTY_PROBE = EnvProbe(
    gui_mode="none",
    has_session_cookie=False,
    has_gui_token=False,
    app_tree="",
    available_tools=[],
    summary_text="",
)

_PROBE_SCRIPT = (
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
    "import importlib.util, json, os\n"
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
    "print(json.dumps({\n"
    "    'gui_mode': gui_mode,\n"
    "    'has_session_cookie': has_session,\n"
    "    'has_gui_token': has_token,\n"
    "    'entries': entries,\n"
    "    'available_tools': cli_tools + avail_py,\n"
    "}))\n"
    "PY"
)


def _format_summary(
    gui_mode: GuiMode,
    has_session_cookie: bool,
    has_gui_token: bool,
    app_tree: str,
    available_tools: list[str],
) -> str:
    """Build a concise <= 2,000 char environment summary for the prompt."""
    lines = [
        "[Environment Probe]",
        f"gui_mode: {gui_mode} | session_cookie: {'yes' if has_session_cookie else 'no'} | gui_token: {'yes' if has_gui_token else 'no'}",
    ]
    if gui_mode == "gui_desktop":
        lines.append(
            "gui_policy: SCREEN-ONLY via gui_screenshot/gui_act (HTTP desktop); NEVER curl or query backend APIs/DBs."
        )
    elif gui_mode == "gui_x11":
        lines.append(
            "gui_policy: SCREEN-ONLY via gui_screenshot/gui_act (X11 DISPLAY=:99); NEVER query backend APIs/DBs."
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


async def probe_environment(environment: BaseEnvironment) -> EnvProbe:
    """Probe the container once via environment.exec. Never raises."""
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

        raw_gui = data.get("gui_mode", "none")
        gui_mode: GuiMode = raw_gui if raw_gui in ("none", "gui_desktop", "gui_x11") else "none"
        has_session = bool(data.get("has_session_cookie", False))
        has_token = bool(data.get("has_gui_token", False))
        raw_entries = data.get("entries")
        if isinstance(raw_entries, list):
            entries = [str(e) for e in raw_entries[:MAX_APP_ENTRIES + 1]]
            app_tree = "\n".join(entries)
        elif isinstance(data.get("app_tree"), str):
            app_tree = data["app_tree"]
        else:
            app_tree = ""
        raw_tools = data.get("available_tools")
        available_tools = [str(t) for t in raw_tools] if isinstance(raw_tools, list) else []

        summary_text = _format_summary(
            gui_mode=gui_mode,
            has_session_cookie=has_session,
            has_gui_token=has_token,
            app_tree=app_tree,
            available_tools=available_tools,
        )
        return EnvProbe(
            gui_mode=gui_mode,
            has_session_cookie=has_session,
            has_gui_token=has_token,
            app_tree=app_tree,
            available_tools=available_tools,
            summary_text=summary_text,
        )
    except Exception:
        return _EMPTY_PROBE
