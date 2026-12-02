"""Build Piper's separately shipped alignment extension in the selected venv."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from .common import PipelineError

PIPER_SDIST_SHA256 = "876952ba7e206957951943f24f0649415fc8c1c513bc8b7e58f2813bd01adb0a"


def ensure_alignment(python: Path, cache: Path, *, offline: bool = False) -> None:
    probe = subprocess.run([str(python), "-c", "import piper.train.vits.monotonic_align"], capture_output=True, text=True)
    if probe.returncode == 0:
        print("Piper monotonic_align: готово")
        return
    target_probe = subprocess.run([str(python), "-c",
        "import importlib.metadata as m; print(m.distribution('piper-tts').locate_file('piper/train/vits/monotonic_align'))"],
        capture_output=True, text=True)
    if target_probe.returncode:
        raise PipelineError("Piper не установлен в выбранном окружении. Сначала установите профиль train.")
    target = Path(target_probe.stdout.strip()) / "monotonic_align"
    build = cache / "native/piper-1.6.0"
    build.mkdir(parents=True, exist_ok=True)
    bundled_pyx = Path(__file__).resolve().parents[2] / "resources" / "native" / "monotonic_align" / "core.pyx"
    installed_pyx = target.parent / "core.pyx"
    if installed_pyx.is_file():
        shutil.copy2(installed_pyx, build / "core.pyx")
    elif bundled_pyx.is_file():
        shutil.copy2(bundled_pyx, build / "core.pyx")
    else:
        archive = build / "piper-1.6.0.tar.gz"
        if not archive.is_file():
            if offline:
                raise PipelineError(f"Нет исходников monotonic_align в offline-режиме: {archive}")
            with urllib.request.urlopen("https://pypi.org/pypi/piper-tts/1.6.0/json", timeout=60) as response:
                metadata = json.load(response)
            source = next(item for item in metadata["urls"] if item["filename"] == "piper_tts-1.6.0.tar.gz")
            with urllib.request.urlopen(source["url"], timeout=120) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != PIPER_SDIST_SHA256:
                raise PipelineError("Piper sdist: SHA256 не совпадает.")
            archive.write_bytes(payload)
        payload = archive.read_bytes()
        if hashlib.sha256(payload).hexdigest() != PIPER_SDIST_SHA256:
            raise PipelineError(f"Повреждены исходники: {archive}")
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            member = next((item for item in tar.getmembers() if item.name.endswith("/monotonic_align/core.pyx")), None)
            if member is None:
                raise PipelineError(f"В архиве {archive} отсутствует monotonic_align/core.pyx.")
            (build / "core.pyx").write_bytes(tar.extractfile(member).read())
    (build / "monotonic_align").mkdir(exist_ok=True)
    (build / "setup.py").write_text(
        "from setuptools import setup, Extension\nimport numpy\nfrom Cython.Build import cythonize\n"
        "setup(name='piper-alignment-local', ext_modules=cythonize([Extension('monotonic_align.core', ['core.pyx'], include_dirs=[numpy.get_include()])], language_level=3))\n",
        encoding="utf-8")
    result = subprocess.run([str(python), "setup.py", "build_ext", "--inplace"], cwd=build)
    if result.returncode:
        raise PipelineError("Не удалось собрать monotonic_align. Нужен C/C++ компилятор: build-essential на Linux или Visual Studio Build Tools C++ на Windows.")
    binaries = [item for item in (build / "monotonic_align").glob("core.*") if item.suffix in (".pyd", ".so")]
    if not binaries: raise PipelineError("Сборка не создала core.pyd/core.so.")
    target.mkdir(parents=True, exist_ok=True)
    for binary in binaries: shutil.copy2(binary, target / binary.name)
    verified = subprocess.run([str(python), "-c", "import piper.train.vits.monotonic_align"])
    if verified.returncode: raise PipelineError("После сборки monotonic_align не импортируется.")
