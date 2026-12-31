"""Produce the mod that players install: one zip for Mod Organizer 2, Vortex or a manual install."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_mo2_cache as cache


NAME = "SkyrimNanite-0.4.2"
ROOT = cache.ROOT
TOOLS = ("SkyrimNaniteBuilder.exe", "snan_cook_world.exe")


def git(*arguments):
    return subprocess.run(["git", "-C", str(ROOT), *arguments], check=True, capture_output=True, text=True).stdout.strip()


def source_note(commit, changed):
    """What the GPL asks for next to the binaries: which source they were built from and how to get it."""
    return (f"{NAME} is free software under the GNU General Public License, version 3. See LICENSE.\n\n"
            f"Built from commit {commit}{' with further changes' if changed else ''}.\n"
            "Matching GPLv3 source and build scripts are available at no charge on GitHub:\n"
            "https://github.com/theosw/SkyrimNanite\n\n"
            "Licenses\\THIRD_PARTY.md lists the libraries and their exact versions.\n")


def files(build):
    """Archive paths, relative to the game's Data folder, and the files behind them."""
    stage = build / "stage/Release"
    plugins = stage / cache.PLUGIN
    own = cache.PLUGIN / "SkyrimNanite"
    result = {cache.PLUGIN / name: plugins / name for name in ("SkyrimNanite.dll", "SkyrimNanite.ini")}
    if (plugins / "SkyrimNanite.ini").read_bytes() != (ROOT / "package" / cache.PLUGIN / "SkyrimNanite.ini").read_bytes():
        raise ValueError("Stale INI. Rebuild Release first.")
    for name in cache.REQUIRED_SHADERS:
        file = plugins / cache.SHADERS / name
        if file.read_bytes() != (ROOT / "src/viewer/Shaders" / name).read_bytes():
            raise ValueError(f"Stale shader {name}. Rebuild Release first.")
        result[cache.PLUGIN / cache.SHADERS / name] = file
    for name in TOOLS:
        staged, built = stage / own / "Tools" / name, build / "Release" / name
        if staged.read_bytes() != built.read_bytes():
            raise ValueError(f"Stale tool {name}. Rebuild Release first.")
        result[own / "Tools" / name] = staged
    notices = ROOT / "docs/third_party"
    if not notices.is_dir() or not any(notices.iterdir()):
        raise ValueError("Missing dependency notices")
    for file in notices.rglob("*"):
        if file.is_file() and file.suffix.lower() in {".md", ".txt"}:
            result[own / "Licenses" / file.relative_to(notices)] = file
    result[own / "Licenses" / "THIRD_PARTY.md"] = ROOT / "docs/THIRD_PARTY.md"
    result[own / "LICENSE"] = ROOT / "LICENSE"
    for file in result.values():
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty release file {file}")
        if file.suffix in {".dll", ".exe"} and re.search(rb"[A-Za-z]:[\\/]Users[\\/]", file.read_bytes()):
            raise ValueError(f"{file.name} names a user's folder. Configure and rebuild Release first.")
    return result


def package(build, destination):
    entries = files(build)
    commit, changed = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / (NAME + ".zip")
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        tmp = Path(temp) / output.name
        with ZipFile(tmp, "w") as archive:
            for path, source in sorted(entries.items()):
                info = ZipInfo(path.as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
                archive.writestr(info, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
            info = ZipInfo((cache.PLUGIN / "SkyrimNanite/SOURCE.txt").as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(info, source_note(commit, changed), compress_type=ZIP_DEFLATED)
        with ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive verification failed")
        tmp.replace(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output} ({len(entries) + 1} files, {output.stat().st_size / 1e6:.1f} MB)\nSHA256 {digest}")
    source = destination / (NAME + "-source.zip")
    if changed:
        source.unlink(missing_ok=True)
        print("Uncommitted changes, so no source archive. Commit first for a zip that you hand out.")
    else:
        git("archive", "--format=zip", f"--prefix={NAME}/", f"--output={source.resolve()}", "HEAD")
        print(f"{source} ({commit})")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "out/build/default")
    parser.add_argument("--out", type=Path, default=ROOT / "out/mod")
    args = parser.parse_args()
    package(args.build_dir, args.out)
