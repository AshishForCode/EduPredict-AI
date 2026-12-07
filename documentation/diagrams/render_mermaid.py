"""Validate Mermaid (.mmd) system design diagrams and export SVG & PNG files."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

DIAGRAMS_DIR: Path = Path(__file__).resolve().parent
MERMAID_CONFIG: Path = DIAGRAMS_DIR / "mermaid_config.json"

DIAGRAM_STEMS: tuple[str, ...] = (
    "01_system_architecture",
    "02_use_case_diagram",
    "03_activity_diagram",
    "04_sequence_diagram",
    "05_dfd_level_0",
    "06_dfd_level_1",
    "07_er_diagram",
    "08_database_schema",
)


def _find_mmdc() -> Path:
    """Locate mermaid-cli executable from PATH or environment."""
    env_path = os.environ.get("MMDC_PATH")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    which_mmdc = shutil.which("mmdc") or shutil.which("mmdc.cmd")
    if which_mmdc:
        return Path(which_mmdc)
    raise FileNotFoundError(
        "Mermaid CLI (mmdc) not found. Set MMDC_PATH or install @mermaid-js/mermaid-cli."
    )


def _find_chrome() -> str | None:
    """Locate local Chromium/Chrome/Edge executable if installed."""
    candidates = (
        os.environ.get("PUPPETEER_EXECUTABLE_PATH"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    )
    for item in candidates:
        if item and Path(item).is_file():
            return item
    return None


def main() -> None:
    mmdc = _find_mmdc()
    chrome_exe = _find_chrome()

    with tempfile.TemporaryDirectory(prefix="edupredict_mmdc_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        puppeteer_cfg = tmp_path / "puppeteer.json"
        profile_dir = tmp_path / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)

        cfg_payload: dict[str, object] = {
            "userDataDir": str(profile_dir),
            "args": [
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-gpu",
                "--headless=new",
            ],
        }
        if chrome_exe:
            cfg_payload["executablePath"] = chrome_exe
        puppeteer_cfg.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

        for stem in DIAGRAM_STEMS:
            mmd_file = DIAGRAMS_DIR / f"{stem}.mmd"
            if not mmd_file.is_file():
                raise FileNotFoundError(f"Missing Mermaid diagram source: {mmd_file}")

            for ext, extra_args in (
                ("svg", []),
                ("png", ["-s", "2"]),
            ):
                out_file = DIAGRAMS_DIR / f"{stem}.{ext}"
                cmd = [
                    str(mmdc),
                    "-i",
                    str(mmd_file),
                    "-o",
                    str(out_file),
                    "-c",
                    str(MERMAID_CONFIG),
                    "-p",
                    str(puppeteer_cfg),
                    "-b",
                    "white",
                    *extra_args,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or not out_file.is_file():
                    raise RuntimeError(
                        f"Mermaid validation/export failed for {mmd_file.name} -> {ext}:\n"
                        f"{proc.stdout}\n{proc.stderr}"
                    )
                print(f"Validated & exported: {out_file.name} ({out_file.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
