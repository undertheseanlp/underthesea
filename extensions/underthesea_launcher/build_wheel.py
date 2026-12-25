"""Prototype: put the native command in a copy of the pure Python wheel of underthesea.

    python -m build --wheel --outdir dist .
    cargo build --release --manifest-path extensions/underthesea_launcher/Cargo.toml
    python extensions/underthesea_launcher/build_wheel.py dist/underthesea-*-py3-none-any.whl \
        extensions/underthesea_launcher/target/release/underthesea linux_x86_64 OUTPUT_FOLDER

The Python command is installed as `underthesea-py`, for the commands which the binary does not handle.
"""
import base64
import hashlib
import sys
import zipfile
from pathlib import Path

PYTHON_COMMAND = '''from underthesea.cli import main as cli


def main():
    cli(prog_name="underthesea")
'''


def main(wheel, binary, platform, output):
    wheel, binary = Path(wheel), Path(binary)
    name, version = wheel.name.split("-")[:2]
    info = f"{name}-{version}.dist-info"
    target = Path(output) / f"{name}-{version}-py3-none-{platform}.whl"
    target.parent.mkdir(parents=True, exist_ok=True)

    files = []
    with zipfile.ZipFile(wheel) as source:
        for item in source.infolist():
            data = source.read(item)
            if item.filename == f"{info}/RECORD":
                continue
            if item.filename == f"{info}/entry_points.txt":
                old = b"underthesea = underthesea.cli:main"
                assert old in data
                data = data.replace(old, b"underthesea-py = underthesea._command:main")
            elif item.filename == f"{info}/WHEEL":
                data = data.replace(b"Root-Is-Purelib: true", b"Root-Is-Purelib: false")
                data = data.replace(b"Tag: py3-none-any", f"Tag: py3-none-{platform}".encode())
            files.append((item.filename, data, 0o644))
    files.append(("underthesea/_command.py", PYTHON_COMMAND.encode(), 0o644))
    files.append((f"{name}-{version}.data/scripts/{binary.name}", binary.read_bytes(), 0o755))

    record = ""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as result:
        for filename, data, mode in files:
            item = zipfile.ZipInfo(filename)
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = (0o100000 | mode) << 16
            result.writestr(item, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            record += f"{filename},sha256={digest},{len(data)}\n"
        result.writestr(f"{info}/RECORD", record + f"{info}/RECORD,,\n")
    print(target)


if __name__ == "__main__":
    main(*sys.argv[1:])
