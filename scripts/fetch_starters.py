"""Download unmodified CS188 SP26 starters and record their provenance."""
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://inst.eecs.berkeley.edu/~cs188/sp26/'


def main():
    dest = ROOT / 'references'
    dest.mkdir(exist_ok=True)
    records = []
    for number, name in enumerate(('search', 'multiagent', 'reinforcement'), 1):
        url = BASE + 'assets/projects/' + name + '.zip'
        archive = dest / (name + '.zip')
        if not archive.exists():
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            # A fresh destination only: rerunning never overwrites implementations.
            if not (ROOT / name).exists():
                for member in z.infolist():
                    target = (ROOT / member.filename).resolve()
                    if not target.is_relative_to(ROOT):
                        raise ValueError('Unsafe archive path')
                z.extractall(ROOT)
        page = dest / f'project{number}.html'
        if not page.exists():
            urllib.request.urlretrieve(BASE + f'projects/proj{number}/', page)
        records.append({'project': number, 'url': url,
                        'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()})
        print(name, archive.stat().st_size, flush=True)
    (dest / 'sources.json').write_text(json.dumps(records, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
