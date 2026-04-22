from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def try_import(name: str) -> str:
    try:
        module = importlib.import_module(name)
        location = getattr(module, "__file__", "<built-in>")
        return f"ok | {location}"
    except Exception as exc:
        return f"failed | {exc}"


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    report_path = project_root / "reports" / "ui_runtime_diagnosis.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    path_summary = path_entries[:12]

    lines = [
        f"sys.executable={sys.executable}",
        f"sys.version={sys.version}",
        f"cwd={Path.cwd()}",
        "PATH summary:",
    ]
    lines.extend([f"- {entry}" for entry in path_summary])
    lines.extend(
        [
            f"mediapipe={try_import('mediapipe')}",
            f"cv2={try_import('cv2')}",
            f"torch={try_import('torch')}",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
