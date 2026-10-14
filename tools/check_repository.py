"""Check tracked/eligible text, local links, contract migration and optional archives."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root',type=Path,help='Explicit local root for immutable original evidence; never inferred from the clone')
    args=parser.parse_args()
    files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    forbidden=[r'\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',r'/(?:home|Users)/[^\s<>]+',
               r'GPU-[a-fA-F0-9-]{36}',r'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----',
               r'(?i)(?:password|passwd|api_key)\s*=\s*[\x22\x27][^\x22\x27\s<>]{4,}']
    checked=0
    for name in filter(None,files):
        path=ROOT/name
        assert path.is_file() and not path.is_symlink(),name
        assert path.stat().st_size<2*1024*1024,('large file',name)
        assert path.suffix not in {'.npz','.npy','.whl','.pdf','.pt','.gz'},('binary evidence',name)
        text=path.read_text()
        assert not any(re.search(pattern,text) for pattern in forbidden),('private content',name)
        if path.suffix=='.md':
            targets=re.findall(r'\]\(([^\s)]+)\)',text)+re.findall(r'(?m)^\[[^\]]+\]:\s*(\S+)',text)
            for target in targets:
                if target.startswith(('http:','https:','mailto:','#')):continue
                assert (path.parent/target.split('#')[0]).exists(),('broken link',name,target)
        checked+=1
    migration=json.loads((ROOT/'provenance/migration.json').read_text())
    entry=next(d for d in migration['documents'] if d['destination'].startswith('contracts/'))
    contract=ROOT/entry['destination']
    original=contract.read_text().replace('](../docs/research/qserve_feature_to_contract_audit.md)','](qserve_feature_to_contract_audit.md)')
    assert hashlib.sha256(original.encode()).hexdigest()==entry['original_sha256'],'non-link contract change'
    assert sha(contract)==entry['destination_sha256']
    archive_count=0
    if args.legacy_root:
        for entry in json.loads((ROOT/'provenance/archive_files.json').read_text())['files']:
            assert sha(args.legacy_root/entry['path'])==entry['sha256'],entry['path']
            archive_count+=1
    print(json.dumps({'files_checked':checked,'links_private_content_contract_checks':'passed',
                      'external_archive_files_verified':archive_count,
                      'external_archives_status':'verified' if args.legacy_root else 'not_checked; supply --legacy-root'},indent=2))


if __name__=='__main__':main()
