"""Check local file links in repository Markdown (excluding code examples)."""
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        cwd=ROOT, text=True,
    ).split('\0')
    checked = 0
    broken = []
    for name in sorted(set(files)):
        path = ROOT / name
        if path.suffix != '.md' or not path.is_file():
            continue
        text = re.sub(r'(?ms)^\s*(`{3,}|~{3,})[^\n]*\n.*?^\s*\1\s*$', '', path.read_text())
        text = re.sub(r'(`+).*?\1', '', text, flags=re.S)
        targets = re.findall(r'\]\(([^\s)]+)\)', text)
        targets += re.findall(r'(?m)^\[[^\]]+\]:\s*(\S+)', text)
        for target in targets:
            parsed = urlsplit(target.strip('<>'))
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            if not (path.parent / unquote(parsed.path)).exists():
                broken.append(f'{name}: {target}')
        checked += 1
    if broken:
        raise SystemExit('Broken local Markdown links:\n' + '\n'.join(broken))
    print(f'Local Markdown links passed ({checked} files checked).')


if __name__ == '__main__':
    main()
