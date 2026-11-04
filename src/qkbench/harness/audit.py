"""Conservative source flags for human review, never correctness gates."""
import re


def audit_flags(code):
    patterns = {
        'qkbench_reference': r'qkbench',
        'repository_reference': r'kernel-agent-bench',
        'sys_path_access': r'\bsys\s*\.\s*path\b',
        'pythonpath_access': r'PYTHONPATH',
        'dynamic_import': r'\bimportlib\b',
        'home_or_repository_path': r'(?:/home/|/root/|/Users/|~/|Path\.home\s*\(|expanduser\s*\(|/[^\s\"\']*kernel-agent-bench)',
        'environment_access': r'\b(?:environ|getenv)\b',
    }
    return [name for name, pattern in patterns.items() if re.search(pattern, code)]
