"""Read full gzip streams and check NIfTI payload size, with a metadata cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import struct


def file_stamp(path):
    s = Path(path).stat()
    return {'size': s.st_size, 'mtime_ns': s.st_mtime_ns, 'inode': s.st_ino}


def inspect(path):
    path = Path(path)
    result = {'path': str(path)}
    try:
        result.update(file_stamp(path))
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                h.update(chunk)
        result['sha256'] = h.hexdigest()
        total = 0
        header = b''
        with gzip.open(path, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                if len(header) < 352:
                    header += chunk[:352-len(header)]
                total += len(chunk)
        if len(header) < 352:
            raise ValueError('NIfTI header is shorter than 352 bytes')
        endian = '<' if struct.unpack('<i', header[:4])[0] == 348 else '>'
        if struct.unpack(endian+'i', header[:4])[0] != 348:
            raise ValueError('Expected a NIfTI-1 single-file header')
        dims = struct.unpack(endian+'8h', header[40:56])
        bitpix = struct.unpack(endian+'h', header[72:74])[0]
        offset = struct.unpack(endian+'f', header[108:112])[0]
        if not 1 <= dims[0] <= 7 or any(v < 1 for v in dims[1:dims[0]+1]):
            raise ValueError(f'Invalid NIfTI dimensions: {dims}')
        if bitpix <= 0 or bitpix % 8 or offset < 352:
            raise ValueError('Invalid NIfTI voxel width or payload offset')
        count = 1
        for value in dims[1:dims[0]+1]:
            count *= value
        required = int(offset) + count * (bitpix//8)
        if total < required:
            raise ValueError(f'Incomplete NIfTI payload: {total} bytes, need {required}')
        result.update(status='ok', uncompressed_bytes=total, required_bytes=required,
                      shape=list(dims[1:dims[0]+1]))
    except Exception as exc:
        result.update(status='bad', error=f'{type(exc).__name__}: {exc}')
    return result


def scan(paths, report_path, *, workers=4, use_cache=True):
    report_path = Path(report_path)
    paths = sorted({str(Path(p).resolve()) for p in paths})
    old = {}
    if use_cache and report_path.exists():
        old = {r['path']: r for r in json.loads(report_path.read_text()).get('files', [])}
    rows, pending = [], []
    for path in paths:
        row = old.get(path)
        try:
            cached = row and row.get('status') == 'ok' and all(row.get(k) == v for k,v in file_stamp(path).items())
        except OSError:
            cached = False
        if cached:
            rows.append(row)
        else:
            pending.append(path)
    print(f'Input integrity: {len(paths)} files, {len(rows)} cached, {len(pending)} full reads', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(inspect, pending), 1):
            rows.append(row)
            if row['status'] == 'bad':
                print(f'BAD: {row["path"]}: {row["error"]}', flush=True)
            elif i % 100 == 0 or i == len(pending):
                print(f'Input integrity: checked {i}/{len(pending)}', flush=True)
    rows.sort(key=lambda r:r['path'])
    bad = [r for r in rows if r['status'] != 'ok']
    report = {'checked_utc':datetime.now(timezone.utc).isoformat(), 'n_files':len(rows),
              'n_bad':len(bad), 'files':rows}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_name(report_path.name+'.tmp')
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(report_path)
    if bad:
        raise RuntimeError(f'{len(bad)} truncated/invalid input files; see {report_path}')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', action='append', default=[])
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no-cache', action='store_true')
    args=parser.parse_args()
    paths=[]
    if args.raw:
        for folder in ['imagesTr','imagesTs','labelsTr','labelsTs']:
            paths.extend((args.raw/folder).glob('*.nii.gz'))
    for name in args.manifest:
        manifest=json.loads(Path(name).read_text())
        for row in manifest['cases']:
            for value in [*row['modalities'].values(), row.get('prediction'), row.get('gt')]:
                if value:
                    paths.append(value['path'] if isinstance(value,dict) else value)
    scan(paths,args.output,workers=args.workers,use_cache=not args.no_cache)
