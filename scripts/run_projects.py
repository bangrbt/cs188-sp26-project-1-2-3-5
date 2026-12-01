"""Reproduce CS188 Projects 1-3 grading and real simulation artifacts.

Usage: python scripts/run_projects.py [--project 1|2|3|all] [--grading-only]
"""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'projects_1_2_3'
NAMES = {'1': 'search', '2': 'multiagent', '3': 'reinforcement'}
EDITED = {'1': {'search.py', 'searchAgents.py'}, '2': {'multiAgents.py'},
          '3': {'valueIterationAgents.py', 'qlearningAgents.py', 'analysis.py'}}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def verify_starter(number):
    name = NAMES[number]
    changed = []
    checked = 0
    with zipfile.ZipFile(ROOT / 'references' / f'{name}.zip') as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith(name + '/'):
                continue
            relative = member.filename[len(name) + 1:]
            path = ROOT / name / relative
            if not path.exists():
                raise RuntimeError(f'Missing starter file: {path}')
            if path.read_bytes() != archive.read(member):
                changed.append(relative)
            checked += 1
    unexpected = set(changed) - EDITED[number]
    if unexpected:
        raise RuntimeError(f'Unexpected changes to official support/test files: {unexpected}')
    return {'starter_files_checked': checked, 'modified_files': sorted(changed),
            'archive_sha256': hashlib.sha256((ROOT / 'references' / f'{name}.zip').read_bytes()).hexdigest()}


def grade(number, dest):
    command = [sys.executable, '-u', 'autograder.py', '--no-graphics']
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT / NAMES[number], capture_output=True,
                            text=True, encoding='utf-8', errors='replace', timeout=600)
    transcript = result.stdout + result.stderr
    (dest / 'autograder.log').write_text(transcript, encoding='utf-8')
    questions = [{'question': q, 'earned': int(a), 'maximum': int(b)}
                 for q, a, b in re.findall(r'### Question (q\d+): (\d+)/(\d+) ###', transcript)]
    expected = {'1': 8, '2': 5, '3': 9}[number]
    passed = (result.returncode == 0 and len(questions) == expected
              and all(q['earned'] >= q['maximum'] for q in questions)
              and '*** FAIL' not in transcript and 'Traceback' not in transcript)
    summary = {'project': int(number), 'command': command, 'exit_code': result.returncode,
               'duration_seconds': time.perf_counter() - started, 'questions': questions,
               'earned': sum(q['earned'] for q in questions),
               'maximum': sum(q['maximum'] for q in questions), 'passed': passed,
               'scope': 'Local official technical tests; excludes online AI reflection.'}
    write_json(dest / 'grades.json', summary)
    print(f"Project {number}: {summary['earned']}/{summary['maximum']} (log saved)", flush=True)
    if not passed:
        raise RuntimeError(f'Grading incomplete or failed; see {dest / "autograder.log"}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', choices=['all', '1', '2', '3'], default='all')
    parser.add_argument('--skip-grading', action='store_true', help='Only regenerate demonstrations')
    parser.add_argument('--grading-only', action='store_true')
    parser.add_argument('--seed', type=int, default=188)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.skip_grading and args.grading_only:
        parser.error('Choose either --skip-grading or --grading-only')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not args.worker:
        projects = list(NAMES) if args.project == 'all' else [args.project]
        for number in projects:
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                       '--project', number, '--seed', str(args.seed)]
            if args.skip_grading:
                command.append('--skip-grading')
            if args.grading_only:
                command.append('--grading-only')
            subprocess.run(command, cwd=ROOT, check=True, timeout=1200)
        print(f'Artifacts: {OUTPUT}', flush=True)
        return
    number = args.project
    dest = OUTPUT / f'project{number}'
    dest.mkdir(exist_ok=True)
    provenance = verify_starter(number)
    grade_summary = None if args.skip_grading else grade(number, dest)
    sys.path.insert(0, str(ROOT / NAMES[number]))
    os.chdir(ROOT / NAMES[number])
    from project_demos import run_demo, grade_figure
    if grade_summary:
        grade_figure(grade_summary, dest)
    if not args.grading_only:
        # Preserve all simulator output as well as structured metrics.
        from contextlib import redirect_stdout
        with (dest / 'demos.log').open('w', encoding='utf-8') as stream, redirect_stdout(stream):
            metrics = run_demo(number, dest, args.seed)
        write_json(dest / 'metrics.json', metrics)
        print(f'Project {number}: simulations and figures saved', flush=True)
    provenance.update({'project': int(number), 'demo_seed': args.seed,
                       'generated_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat(),
                       'python': sys.version, 'assignment': f'https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj{number}/'})
    write_json(dest / 'provenance.json', provenance)


if __name__ == '__main__':
    main()
