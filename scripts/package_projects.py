"""Validate evidence and package only the required editable submission files."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import zipfile

from run_projects import EDITED, NAMES, OUTPUT, ROOT, verify_starter, write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    submissions = ROOT / 'submissions'
    submissions.mkdir(exist_ok=True)
    records = []
    for number, name in NAMES.items():
        evidence = OUTPUT / f'project{number}'
        provenance = verify_starter(number)
        grades = json.loads((evidence / 'grades.json').read_text(encoding='utf-8'))
        metrics = json.loads((evidence / 'metrics.json').read_text(encoding='utf-8'))
        if not grades['passed']:
            raise RuntimeError(f'Project {number}: incomplete official grading')
        if 'OK' not in (evidence / 'edge_checks.log').read_text(encoding='utf-8'):
            raise RuntimeError(f'Project {number}: additional checks did not pass')
        # Decode each image, including every animation frame, before delivery.
        from PIL import Image
        for path in list(evidence.glob('*.png')) + list(evidence.glob('*.gif')):
            with Image.open(path) as image:
                for frame in range(getattr(image, 'n_frames', 1)):
                    image.seek(frame)
                    image.load()
        archive = submissions / f'project{number}.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as target:
            for relative in sorted(EDITED[number]):
                target.write(ROOT / name / relative, arcname=relative)
        record = {'project': int(number), 'technical_score': f"{grades['earned']}/{grades['maximum']}",
                  'source_directory': name, 'source_integrity': provenance,
                  'submission': {'path': archive.relative_to(ROOT).as_posix(), 'sha256': sha(archive)},
                  'source_files': [{'path': (ROOT/name/f).relative_to(ROOT).as_posix(),
                                    'sha256': sha(ROOT/name/f)} for f in sorted(EDITED[number])],
                  'artifacts': [{'path': p.relative_to(OUTPUT).as_posix(), 'bytes': p.stat().st_size,
                                 'sha256': sha(p)} for p in sorted(evidence.iterdir()) if p.is_file()]}
        records.append(record)
        print(f"Project {number}: {record['technical_score']}, original support/test files intact, images decoded")
    import matplotlib
    import PIL
    manifest = {'generated_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat(),
                'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                                'matplotlib': matplotlib.__version__, 'Pillow': PIL.__version__},
                'projects': records,
                'png_count': len(list(OUTPUT.rglob('*.png'))), 'gif_count': len(list(OUTPUT.rglob('*.gif'))),
                'note': 'Technical local results only. Online reflection and submission not performed.'}
    write_json(OUTPUT / 'manifest.json', manifest)
    print(f"Validated {manifest['png_count']} PNG and {manifest['gif_count']} GIF files; submission ZIPs ready.")


if __name__ == '__main__':
    main()
