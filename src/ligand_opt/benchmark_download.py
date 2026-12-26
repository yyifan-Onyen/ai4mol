"""Pinned benchmark assets. Large files and extraction stay on the configured data root."""
from __future__ import annotations

import hashlib
import lzma
import os
import shutil
import tarfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import requests

from .benchmark_assets import RELEASE_FILES
from .utils import write_json

DATA_ROOT = Path(os.environ.get("LIGOPT_DATA_ROOT", "~/.local/share/ai4mol")).expanduser()
SOURCES = {
    'dockstring': ('dockstring/dockstring', 'b5398322da8864fc6ac54061582db0850483a309'),
    'molgenbench': ('Intelligent-Drug-Discovery-Lab/MolGenBench',
                    '126e73134959e817d18f432c01d9023e0774fb8a'),
}
MOLGEN_FILE = {
    'name': 'MolGenBench_Version4.zip', 'size': 5381684964,
    'md5': '08739fa1d1c2d1709f1dbcc0886f7386',
    'url': 'https://zenodo.org/api/records/20233505/files/MolGenBench_Version4.zip/content',
}
DOCKSTRING_FILES = [
    {'name': 'dockstring-dataset.tsv', 'size': 99384215,
     'md5': 'd0553abd8563bfbbe862eb1d7ec6be6d',
     'url': 'https://ndownloader.figshare.com/files/35948138'},
    {'name': 'cluster_split.tsv', 'size': 25023533,
     'md5': '46660336fbc138d5429c3137f081a423',
     'url': 'https://ndownloader.figshare.com/files/35948123'},
]


def checksums(path: Path) -> dict:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            md5.update(block)
            sha.update(block)
    return {'md5': md5.hexdigest(), 'sha256': sha.hexdigest(), 'bytes': path.stat().st_size}


def verify(path: Path, spec: dict) -> dict:
    sums = checksums(path)
    if sums['bytes'] != spec['size'] or sums['md5'] != spec['md5']:
        raise ValueError(f'Checksum/size mismatch: {path}')
    return sums


def download(spec: dict, directory: Path, workers: int = 8) -> dict:
    """Resume independently checked HTTP ranges; publish only after official MD5 passes."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / spec['name']
    if path.exists():
        return {**spec, **verify(path, spec), 'path': str(path)}
    chunks = directory / (spec['name'] + '.chunks')
    chunks.mkdir(exist_ok=True)
    size = spec['size']
    chunk_size = 64 * 1024 * 1024

    def part(index):
        start, end = index * chunk_size, min((index + 1) * chunk_size, size) - 1
        dest = chunks / f'{index:05d}'
        if dest.exists() and dest.stat().st_size == end - start + 1:
            return dest
        for attempt in range(5):
            try:
                # Unique query avoids stale signed redirects and cached partial responses.
                url = spec['url'] + ('&' if '?' in spec['url'] else '?')
                url += f'ligopt_range={index}_{time.time_ns()}'
                with requests.get(url, headers={'Range': f'bytes={start}-{end}'},
                                  stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    expected = f'bytes {start}-{end}/{size}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError(f'Server did not honor range {expected}')
                    temp = dest.with_suffix('.part')
                    with temp.open('wb') as stream:
                        for block in response.iter_content(1024 * 1024):
                            stream.write(block)
                    if temp.stat().st_size != end - start + 1:
                        raise ValueError('Incomplete range')
                    temp.replace(dest)
                    return dest
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(min(2 ** attempt, 16))

    count = (size + chunk_size - 1) // chunk_size
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(part, range(count)))
    temp = path.with_suffix(path.suffix + '.part')
    with temp.open('wb') as output:
        for item in parts:
            with item.open('rb') as stream:
                shutil.copyfileobj(stream, output, length=4 * 1024 * 1024)
    sums = verify(temp, spec)
    temp.replace(path)
    shutil.rmtree(chunks)
    return {**spec, **sums, 'path': str(path)}


def extraction_path(output: Path, name: str) -> Path:
    member = PurePosixPath(name)
    dest = (output / name).resolve()
    if member.is_absolute() or '..' in member.parts or not dest.is_relative_to(output):
        raise ValueError(f'Unsafe extraction destination: {name}')
    return dest


def extract_zip(archive: Path, output: Path, inputs_only: bool = False) -> dict:
    """Extract official inputs, excluding generated model outputs; reject unsafe paths."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    count = total = 0
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            member_path = PurePosixPath(member.filename)
            if (member_path.is_absolute() or '..' in member_path.parts
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f'Unsafe archive member: {member.filename}')
            if member.is_dir():
                continue
            if inputs_only:
                name = Path(member.filename).name
                keep = ('reference_active_molecules' in Path(member.filename).parts
                        or name.endswith(('_prep.pdb', '_pocket10.pdb', '_lig.sdf'))
                        or name.lower().startswith(('readme', 'license')))
                if not keep:
                    continue
            dest = extraction_path(output, member.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            valid = False
            if dest.is_file() and dest.stat().st_size == member.file_size:
                crc = 0
                with dest.open('rb') as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                        crc = zlib.crc32(block, crc)
                valid = crc == member.CRC
            if not valid:
                # CRC is checked by ZipFile before publishing, preserving an existing file
                # if extraction is interrupted or the archive member is corrupt.
                temp = dest.with_name(dest.name + '.part')
                with zipped.open(member) as source, temp.open('wb') as target:
                    shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
                temp.replace(dest)
            count += 1
            total += member.file_size
    return {'files': count, 'uncompressed_bytes': total, 'inputs_only': inputs_only}


def extract_xz(archive: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    dest = output / archive.stem
    temp = dest.with_name(dest.name + '.part')
    digest = hashlib.sha256()
    total = 0
    with lzma.open(archive, 'rb') as source, temp.open('wb') as target:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            target.write(block)
            digest.update(block)
            total += len(block)
    temp.replace(dest)
    return {'files': 1, 'uncompressed_bytes': total, 'path': str(dest),
            'sha256': digest.hexdigest()}


def extract_tar(archive: Path, output: Path) -> dict:
    """Extract only directories and regular files; never follow archive links."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    count = total = 0
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            dest = extraction_path(output, member.name)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f'Unsafe archive member: {member.name}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.name + '.part')
            with tar.extractfile(member) as source, temp.open('wb') as target:
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            if temp.stat().st_size != member.size:
                raise ValueError(f'Incomplete extraction: {member.name}')
            temp.replace(dest)
            count += 1
            total += member.size
    return {'files': count, 'uncompressed_bytes': total}


def fetch_benchmark(name: str, data_root: Path = DATA_ROOT, workers: int = 8,
                    scope: str = 'inputs') -> dict:
    if name not in SOURCES or scope not in ('inputs', 'full'):
        raise ValueError('Unknown benchmark or download scope')
    if not 1 <= workers <= 16:
        raise ValueError('workers must be between 1 and 16')
    base = data_root.resolve() / 'datasets' / name
    raw = base / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    repo, commit = SOURCES[name]
    source_url = f'https://codeload.github.com/{repo}/zip/{commit}'
    source_zip = raw / 'source.zip'
    if not source_zip.exists():
        with requests.get(source_url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            temp = source_zip.with_suffix('.zip.part')
            with temp.open('wb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
            temp.replace(source_zip)
    extract_zip(source_zip, base / 'source')
    specs = (RELEASE_FILES[name] if scope == 'full' else
             DOCKSTRING_FILES if name == 'dockstring' else [MOLGEN_FILE])
    if name == 'dockstring' and scope == 'full':
        with ThreadPoolExecutor(max_workers=workers) as pool:
            files = list(pool.map(lambda spec: download(spec, raw, 1), specs))
    else:
        files = [download(spec, raw, workers) for spec in specs]
    # Persist completed downloads before potentially lengthy extraction.
    write_json(base / f'download_files_{scope}.json', files)
    extraction = None
    if name == 'molgenbench':
        extraction = extract_zip(raw / MOLGEN_FILE['name'], base / 'extracted',
                                 inputs_only=scope != 'full')
        if scope == 'full':
            extraction['sampling_raw_version1'] = extract_tar(
                raw / 'sampling_raw_version1.tar.gz', base / 'extracted/sampling_raw_version1')
    elif scope == 'full':
        archives = [raw / spec['name'] for spec in specs if spec['name'].endswith('.xz')]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            extracted = list(pool.map(lambda p: extract_xz(p, base / 'extracted/poses'), archives))
        extraction = {'files': len(extracted),
                      'uncompressed_bytes': sum(r['uncompressed_bytes'] for r in extracted),
                      'poses': extracted}
    report = {
        'benchmark': name, 'source_repository': repo, 'source_commit': commit,
        'source_url': source_url, 'source_archive': checksums(source_zip), 'files': files,
        'extraction': extraction,
        'download_scope': scope,
        'scope': ('All pinned official release files downloaded and fully extracted.'
                  if scope == 'full' else
                  'Main score table, official cluster split, all 58 receptor/box files; '
                  'optional precomputed ligand pose archives excluded.' if name == 'dockstring'
                  else 'Full Version4 archive; only benchmark inputs extracted. '
                       'Separate historical sampling_raw_version1 output archive excluded.'),
    }
    write_json(base / f'download_manifest_{scope}.json', report)
    # A subsequent inputs-only check must not erase the full-release manifest.
    if scope == 'full' or not (base / 'download_manifest_full.json').exists():
        write_json(base / 'download_manifest.json', report)
    return report
