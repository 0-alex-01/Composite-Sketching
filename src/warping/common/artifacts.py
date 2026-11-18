"""Local experiment paths and Git provenance (never creates commits)."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import subprocess


REPOSITORY = Path(__file__).resolve().parents[3]


def git_value(*arguments):
    try:
        return subprocess.check_output(
            ['git', '-C', str(REPOSITORY), *arguments],
            text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance():
    return {'branch': git_value('symbolic-ref', '--short', 'HEAD'),
            'commit': git_value('rev-parse', 'HEAD')}


def run_path(output, feature, image_path):
    """Explicit output roots are respected; defaults separate branch and feature."""
    if output is None:
        branch = git_value('symbolic-ref', '--short', 'HEAD')
        identity = branch or git_value('rev-parse', '--short', 'HEAD') or 'no-git'
        slug = re.sub(r'[^a-zA-Z0-9._-]+', '-', identity).strip('.-') or 'branch'
        # Keep branch names such as feature/a and feature-a distinct, also on Windows.
        suffix = hashlib.sha256(identity.encode()).hexdigest()[:8]
        output = REPOSITORY/'data'/'warping'/'runs'/f'{slug}-{suffix}'/feature
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    return Path(output)/timestamp/Path(image_path).stem
