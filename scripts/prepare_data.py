#!/usr/bin/env python3
"""Download and verify the datasets used by CSG-Mamba (requires Pillow)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CLINIC_REPO = 'Aeoo/CVC-ClinicDB'
CLINIC_REV = '01b163ccf124e2990f347125cca8415f5f64d513'
KVASIR_URL = 'https://datasets.simula.no/downloads/kvasir-seg.zip'
COLON_URL = 'https://huggingface.co/datasets/Zyna1121/lightpranet-polyp-data/resolve/main/TestDataset.zip'
EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    # An existing, valid ZIP can be reused; curl resumes interrupted downloads.
    if dest.exists() and zipfile.is_zipfile(dest):
        return
    subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '20',
                    '-C', '-', '-o', str(dest), url], check=True)


def write_file(dest, content):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.read_bytes() != content:
            raise RuntimeError(f'Refusing to overwrite different data: {dest}')
        return
    part = dest.with_name(dest.name + '.part')
    part.write_bytes(content)
    part.replace(dest)


def prepare_kvasir(data, archive):
    with zipfile.ZipFile(archive) as z:
        images = {Path(n).name: n for n in z.namelist()
                  if n.startswith('Kvasir-SEG/images/') and Path(n).suffix.lower() in EXTS}
        masks = {Path(n).name: n for n in z.namelist()
                 if n.startswith('Kvasir-SEG/masks/') and Path(n).suffix.lower() in EXTS}
        assert images.keys() == masks.keys() and len(images) == 1000
        names = sorted(images)
        random.Random(42).shuffle(names)
        splits = {'train': names[:800], 'val': names[800:900], 'test': names[900:]}
        for split, files in splits.items():
            for name in files:
                for kind, entries in [('images', images), ('masks', masks)]:
                    write_file(data / 'Kvasir-SEG' / split / kind / name, z.read(entries[name]))
        manifest = {'seed': 42, 'algorithm': 'sorted filenames; random.Random(42).shuffle; 800/100/100',
                    'note': 'Generated split; the project does not supply the original experiment split.',
                    'splits': {k: sorted(v) for k, v in splits.items()}}
        (data / 'Kvasir-SEG' / 'splits.json').write_text(json.dumps(manifest, indent=2) + '\n')


def prepare_colon(data, archive):
    with zipfile.ZipFile(archive) as z:
        for kind in ['images', 'masks']:
            prefix = f'TestDataset/CVC-ColonDB/{kind}/'
            files = [n for n in z.namelist() if n.startswith(prefix) and Path(n).suffix.lower() in EXTS]
            assert len(files) == 380, (kind, len(files))
            for name in files:
                write_file(data / 'CVC-ColonDB' / kind / Path(name).name, z.read(name))


def prepare_clinic(data, cache, workers):
    index = cache / 'clinicdb_source.json'
    if index.exists():
        source = json.loads(index.read_text())
        assert source['revision'] == CLINIC_REV and source['repo'] == CLINIC_REPO
    else:
        with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{CLINIC_REPO}/revision/{CLINIC_REV}', timeout=60) as r:
            info = json.load(r)
        source = {'repo': CLINIC_REPO, 'revision': CLINIC_REV,
                  'files': [s['rfilename'] for s in info['siblings']]}
        index.write_text(json.dumps(source, indent=2) + '\n')
    files = [f for f in source['files'] if Path(f).suffix.lower() in EXTS]
    assert len(files) == 1224
    targets = [(f, data / 'CVC-ClinicDB' / Path(f).parts[-2] / Path(f).name) for f in files]
    assert len({str(p) for _, p in targets}) == 1224, 'Duplicate source filenames'

    def fetch(item):
        name, dest = item
        if dest.exists() and dest.stat().st_size:
            return
        url = f'https://huggingface.co/datasets/{CLINIC_REPO}/resolve/{CLINIC_REV}/{name}'
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    content = r.read()
                if not content:
                    raise RuntimeError(f'Empty response: {url}')
                write_file(dest, content)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, future in enumerate(as_completed([pool.submit(fetch, t) for t in targets]), 1):
            future.result()
            if i % 100 == 0 or i == len(targets):
                print(f'CVC-ClinicDB: {i}/{len(targets)} files', flush=True)


def validate(data):
    from PIL import Image
    groups = [('Kvasir-SEG/train', 800), ('Kvasir-SEG/val', 100), ('Kvasir-SEG/test', 100),
              ('CVC-ClinicDB', 612), ('CVC-ColonDB', 380)]
    report = {'groups': {}, 'total_pairs': 0}
    kvasir_sets = []
    for group, count in groups:
        base = data / group
        images = sorted(p for p in (base / 'images').iterdir() if p.suffix.lower() in EXTS)
        masks = sorted(p for p in (base / 'masks').iterdir() if p.suffix.lower() in EXTS)
        assert len(images) == len(masks) == count, (group, len(images), len(masks))
        # Match the actual loader's independent lexicographic sorting.
        assert [p.stem for p in images] == [p.stem for p in masks], group
        hashes = []
        for image, mask in zip(images, masks):
            with Image.open(image) as im, Image.open(mask) as ma:
                im.convert('RGB').load()
                gray = ma.convert('L')
                gray.load()
                assert im.size == ma.size, (image, im.size, ma.size)
                assert gray.getextrema()[0] < 128 <= gray.getextrema()[1], mask
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            hashes.append(digest)
        if group.startswith('Kvasir-SEG/'):
            kvasir_sets.append(set(hashes))
        report['groups'][group] = {'pairs': count, 'all_files_decoded': True,
                                 'paired_names_and_dimensions_match': True,
                                 'unique_image_sha256': len(set(hashes))}
        report['total_pairs'] += count
        print(f'Verified {group}: {count} image/mask pairs', flush=True)
    assert all(not a & b for i, a in enumerate(kvasir_sets) for b in kvasir_sets[i + 1:]), 'Kvasir split leakage'
    report['kvasir_splits_disjoint_by_image_sha256'] = True
    (data / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    data = args.data_dir.resolve()
    cache = data / '.downloads'
    cache.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        download(KVASIR_URL, cache / 'kvasir-seg.zip')
        download(COLON_URL, cache / 'TestDataset.zip')
        prepare_kvasir(data, cache / 'kvasir-seg.zip')
        prepare_colon(data, cache / 'TestDataset.zip')
        prepare_clinic(data, cache, args.workers)
        sources = {'Kvasir-SEG': {'url': KVASIR_URL},
                   'CVC-ColonDB': {'url': COLON_URL, 'archive_subdir': 'TestDataset/CVC-ColonDB'},
                   'CVC-ClinicDB': {'repo': CLINIC_REPO, 'revision': CLINIC_REV,
                                    'note': 'All mirror splits merged for zero-shot evaluation.'}}
        for name in ['kvasir-seg.zip', 'TestDataset.zip']:
            sources[name] = {'sha256': hashlib.sha256((cache / name).read_bytes()).hexdigest()}
        (data / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    validate(data)


if __name__ == '__main__':
    main()
