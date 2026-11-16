"""Download the published CMU eVTOL source release."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / 'data/raw'


def metadata(url: str) -> dict:
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def digest(path: Path, algorithm: str) -> str:
    checksum = hashlib.new(algorithm)
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def download(url: str, path: Path, size: int, md5: str | None = None) -> None:
    if path.exists() and path.stat().st_size == size and (not md5 or digest(path, 'md5') == md5):
        print(f'verified {path.name}', flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    with urlopen(url, timeout=120) as source, temporary.open('wb') as output:
        for block in iter(lambda: source.read(1 << 20), b''):
            output.write(block)
    if temporary.stat().st_size != size or (md5 and digest(temporary, 'md5') != md5):
        raise ValueError(f'incomplete or corrupt download: {path}')
    temporary.replace(path)
    print(f'downloaded {path.name}', flush=True)


def main() -> None:
    files = metadata('https://api.figshare.com/v2/articles/14226830')['files']
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(lambda item: download(
            item['download_url'], ROOT / 'cmu_evtol' / item['name'],
            item['size'], item.get('supplied_md5'),
        ), files))


if __name__ == '__main__':
    main()
