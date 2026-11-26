"""Download and verify the official HYDRA maritime battery release."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import requests

RECORD = 'https://zenodo.org/api/records/13318553'
DEST = Path('data/raw/hydra')


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(item: dict) -> None:
    path = DEST / item['key']
    expected = item['checksum'].split(':', 1)[1]
    size = item['size']
    if path.exists() and path.stat().st_size == size and md5(path) == expected:
        print(f'verified {path.name}', flush=True)
        return
    part = path.with_name(path.name + '.part')
    for attempt in range(5):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if offset == size and md5(part) == expected:
                part.replace(path)
                print(f'verified {path.name}', flush=True)
                return
            part.unlink()
            offset = 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            with requests.get(item['links']['self'], headers=headers, stream=True,
                              timeout=(30, 180)) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    raise ValueError(f'server did not resume {path.name}')
                with part.open('ab' if offset else 'wb') as output:
                    for chunk in response.iter_content(4 << 20):
                        if chunk:
                            output.write(chunk)
            if part.stat().st_size != size or md5(part) != expected:
                raise ValueError(f'size/checksum mismatch: {path.name}')
            part.replace(path)
            print(f'downloaded {path.name} ({size / 1e9:.2f} GB)', flush=True)
            return
        except (requests.RequestException, ValueError) as exc:
            print(f'retrying {path.name}: {exc}', flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f'failed to download {path.name}')


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    response = requests.get(RECORD, timeout=60)
    response.raise_for_status()
    files = response.json()['files']
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, files))


if __name__ == '__main__':
    main()
