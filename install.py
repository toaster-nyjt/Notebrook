"""Sets everything up, or checks it: git and ffmpeg if missing, third-party code at the tested commits, both Python environments, every model file with its checksum, and whether PyTorch can use the graphics card.

    python install.py            # needs uv and curl (Windows has curl); safe to run again: only what is missing is fetched
    python install.py --check    # fetch nothing, only report

By hand: MuScriptor's weights need its licence accepted (CC BY-NC 4.0): download model.safetensors and config.json from the page in config.yaml to
models/muscriptor/medium/. Downloads go through curl, because the environment's Python couldn't reach some hosts on the computer it was made on.
The start script ("Start Notebrook.bat") runs the same steps from the setup page (app/launch.py).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
STAMP = TOOLS / "installed.json"
CUDA = "https://download.pytorch.org/whl/cu128"
ENVS = {".venv": (["torch==2.11.0+cu128", "torchaudio==2.11.0+cu128"], ["setuptools==78.1.0", "-r", "requirements.txt"], "requirements.lock.txt", "adtof-pytorch"),
        ".venv-dettato": (["torch==2.11.0+cu128"], [], "requirements-dettato.lock.txt", "dettato")}
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
REPORT = None      # the setup page's: called with what is being done (item=...) and with each download (download=path, total=bytes)


def say(**info):
    if REPORT:
        REPORT(**info)


def config() -> dict:
    import yaml
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def run(*cmd):
    print("  " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def size_of(url: str) -> int:
    """The download's size, for the setup page's bar (0 if the host doesn't say)."""
    head = subprocess.run(["curl", "-sIL", "--fail", url], capture_output=True, text=True).stdout.lower().split("content-length:")
    return int(head[-1].split()[0]) if len(head) > 1 and head[-1].split()[0].isdigit() else 0


def download(url: str, path: Path) -> bool:
    """Tried again on a hiccup, and continued where a broken-off download stopped (the .part file). False if it still failed: the install goes on, and names it at the end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if REPORT:
        say(download=part, total=size_of(url))
    try:
        run("curl", "-L", "--fail", "--retry", "5", "--retry-all-errors", "--retry-delay", "5", "-C", "-", "-o", part, url)
    except subprocess.CalledProcessError:
        return False
    finally:
        say(download=None, total=0)
    part.replace(path)
    return True


def host(url: str) -> str:
    return url.split("/")[2]


def use_tools():
    """Puts the programs fetched into tools/ first on the PATH (the start script's uv too), for this process and the ones it starts."""
    have = [str(d) for d in [TOOLS / "uv", *(TOOLS / name / t["bin"] for name, t in config()["tools"].items())] if d.exists()]
    os.environ["PATH"] = os.pathsep.join(have + [os.environ.get("PATH", "")])


def tools(check: bool) -> list:
    """git and ffmpeg, only if the computer doesn't have them: the tested versions, checked against their checksums."""
    bad = []
    use_tools()
    for name, t in config()["tools"].items():
        if shutil.which(name):
            continue
        if check:
            bad.append(f"{name} is missing")
            continue
        say(item=name)
        archive = TOOLS / f"{name}.zip"
        if not download(t["url"], archive):
            bad.append(f"{name} is missing: {host(t['url'])} could not be reached")
            continue
        if sha256(archive) != t["sha256"]:
            archive.unlink()
            bad.append(f"{name}: the download's checksum differs from config.yaml")
            continue
        unpacked = TOOLS / f"{name}.unpacking"
        shutil.rmtree(unpacked, ignore_errors=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked)
        (unpacked / t["inside"]).rename(TOOLS / name)
        shutil.rmtree(unpacked, ignore_errors=True)
        archive.unlink()
        use_tools()
    return bad


def has(python: Path, package: str) -> bool:
    return python.exists() and not subprocess.run([str(python), "-c", f"import importlib.metadata as m; m.version('{package}')"], capture_output=True).returncode


def environments(check: bool) -> list:
    """The editable package goes in last, so an environment that has it was finished; one that doesn't was interrupted, and is completed."""
    bad = []
    for name, (torch, packages, lock, editable) in ENVS.items():
        python = ROOT / name / "Scripts" / "python.exe"
        if not has(python, editable):
            if check:
                bad.append(f"{name} is missing or incomplete")
                continue
            say(item=name)
            if not python.exists():
                run("uv", "venv", "--python", "3.11", name)
            run("uv", "pip", "install", "--python", name, *torch, "--index-url", CUDA)
            if packages:
                run("uv", "pip", "install", "--python", name, *packages, "-c", lock)
            run("uv", "pip", "install", "--python", name, "-e", f"third_party/{editable}", "-c", lock)
    return bad + yt_dlp(check)


def yt_dlp(check: bool) -> list:
    """The app takes songs from video links with yt-dlp. Always its newest release (not in the lock): the sites change, and old versions stop working."""
    if check:
        return [] if has(PYTHON, "yt-dlp") else ["yt-dlp is missing"]
    say(item="yt-dlp")
    run("uv", "pip", "install", "--python", ".venv", "--upgrade", "yt-dlp")
    return []


def third_party(check: bool) -> list:
    bad = []
    for name, r in config()["third_party"].items():
        d = ROOT / "third_party" / name
        if not d.exists() and not check:
            say(item=name)
            run("git", "clone", "-q", r["url"], d)
            run("git", "-C", d, "checkout", "-q", r["commit"])
        at = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if d.exists() else "missing"
        if at != r["commit"]:
            bad.append(f"third_party/{name}: {at}, tested with {r['commit']}")
    return bad


def by_hand() -> dict:
    """The files each person downloads themselves (MuScriptor's): path -> checksum."""
    return {ROOT / n: f["sha256"] for n, f in config()["files"].items() if f["url"] is None}


def models(check: bool) -> list:
    cfg, bad = config(), []
    failed = set()
    if not check and any(f["url"] == "zip" and not (ROOT / name).exists() for name, f in cfg["files"].items()):
        say(item="GAME")
        archive = ROOT / "models" / "game" / "game.zip"
        if download(cfg["game_zip"], archive):
            with zipfile.ZipFile(archive) as z:
                z.extractall(archive.parent)
            archive.unlink()
        else:
            failed.add("zip")
    for name, f in cfg["files"].items():
        path, url = ROOT / name, f["url"]
        if not path.exists() and url and url != "zip" and not check:
            say(item=name)
            if not download(url, path):
                failed.add(url)
        if not path.exists():
            where = cfg["game_zip"] if url == "zip" else url
            bad.append(f"{name} is missing" + (f": download it by hand from {cfg['muscriptor_page']}" if url is None else
                                               f": {host(where)} could not be reached" if url in failed else ""))
        else:
            say(item=f"checking {name}")
            if sha256(path) != f["sha256"]:
                bad.append(f"{name}: checksum differs from config.yaml")
    return bad


def cuda(check: bool = False) -> list:
    """Whether PyTorch can use the graphics card (it can't without an NVIDIA card, or with a driver too old for CUDA 12.8)."""
    if not PYTHON.exists():
        return []
    say(item="graphics card")
    out = subprocess.run([str(PYTHON), "-c", "import torch; print(torch.cuda.is_available())"], capture_output=True, text=True, cwd=ROOT)
    return [] if out.stdout.strip() == "True" else ["PyTorch can't use the graphics card: Notebrook needs an NVIDIA card, with its newest driver (nvidia.com)"]


def fingerprint() -> dict:
    """What an install is made from: when one of these files changes (an update), the start script opens the setup page again."""
    return {n: sha256(ROOT / n) for n in ("config.yaml", "requirements.txt", "requirements.lock.txt", "requirements-dettato.lock.txt")}


def stamp():
    TOOLS.mkdir(exist_ok=True)
    STAMP.write_text(json.dumps(fingerprint(), indent=1), encoding="utf-8", newline="")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        import yaml  # noqa: F401
    except ImportError:                                        # started with a bare Python: go on inside uv's, which has it
        return subprocess.run(["uv", "run", "--no-project", "--python", "3.11", "--with", "pyyaml", "python", __file__, *sys.argv[1:]]).returncode
    bad = tools(args.check)
    bad += third_party(args.check) + environments(args.check) + models(args.check)
    bad += cuda(args.check)
    if not bad:
        stamp()
    print("\n".join(bad + ["run install.py again to fetch what is missing"]) if bad else "everything is in place")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
