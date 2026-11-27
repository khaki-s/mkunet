"""Read public repositories at pinned commits; no training or code execution."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent / 'literature'
REPOS = ['LezJ/SimMLM', 'SLDGroup/LoMix', 'Xiangxu-0103/LiMoE',
         'qiuzh20/gated_attention', 'facebookresearch/TarMAC',
         'bytedance/Sa2VA', 'HKUST-LongGroup/STAMP', 'MIC-DKFZ/nnInteractive']
records = json.loads((ROOT / 'miccai_29_verification.json').read_text())
for r in records:
    for url in r.get('code_links', []):
        if 'github.com/' in url:
            REPOS.append('/'.join(url.split('github.com/')[1].strip('/').split('/')[:2]).removesuffix('.git'))

def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'BraTS-Research-Audit'})
    with urllib.request.urlopen(req, timeout=35) as response:
        return response.read()

def fetch(repo):
    row = {'repo': repo, 'url': 'https://github.com/' + repo}
    folder = ROOT / 'repositories' / repo.replace('/', '__')
    folder.mkdir(parents=True, exist_ok=True)
    try:
        info = json.loads(get('https://api.github.com/repos/' + repo))
        row.update(default_branch=info['default_branch'], license=(info.get('license') or {}).get('spdx_id'))
        commit = json.loads(get(f'https://api.github.com/repos/{repo}/commits/{info["default_branch"]}'))
        row['commit'] = commit['sha']
        tree = json.loads(get(f'https://api.github.com/repos/{repo}/git/trees/{row["commit"]}?recursive=1'))
        paths = [p['path'] for p in tree['tree'] if p['type'] == 'blob']
        row['python_files'] = sum(p.endswith('.py') for p in paths)
        row['tree_truncated'] = tree.get('truncated', False)
        (folder / 'tree.json').write_text(json.dumps(paths, indent=2))
        chosen = [p for p in paths if p.lower() in ('readme.md', 'license', 'license.md', 'license.txt')]
        # Focused original source; avoid checkpoints/data and large bulk downloads.
        if repo in REPOS[:5]:
            chosen += [p for p in paths if p.endswith('.py') and any(s in p.lower() for s in ('loss', 'moe', 'mo_me', 'dmome', 'model', 'attention', 'train'))][:30]
        else:
            chosen += [p for p in paths if p.endswith('.py') and any(s in p.lower() for s in ('model', 'loss', 'agent', 'infer'))][:6]
        row['files'] = []
        for path in dict.fromkeys(chosen):
            try:
                content = get(f'https://raw.githubusercontent.com/{repo}/{row["commit"]}/{path}')
                local = folder / path
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(content)
                row['files'].append({'path': path, 'sha256': hashlib.sha256(content).hexdigest()})
            except Exception as exc:
                row.setdefault('file_errors', []).append({'path': path, 'error': str(exc)})
    except Exception as exc:
        row['error'] = str(exc)
    (folder / 'verification.json').write_text(json.dumps(row, indent=2))
    print(repo, row.get('commit', ''), row.get('python_files'), row.get('error', ''), flush=True)
    return row

if __name__ == '__main__':
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        output = list(pool.map(fetch, dict.fromkeys(REPOS)))
    (ROOT / 'repository_verification.json').write_text(json.dumps(output, indent=2))
