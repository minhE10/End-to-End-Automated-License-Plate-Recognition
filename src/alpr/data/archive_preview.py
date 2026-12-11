"""Read a bounded Base sample from archives without extracting to disk."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import tarfile
import zipfile

ARCHIVE_SUFFIXES = ('.zip', '.tar', '.tar.xz', '.txz', '.tar.gz', '.tgz', '.tar.bz2')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
MAX_IMAGE_BYTES = 32 * 1024 * 1024


def archive_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob('*') if p.is_file()
                  and p.name.lower().endswith(ARCHIVE_SUFFIXES))


def iter_base_images(archive: Path, diagnostics: dict, max_members: int | None = None):
    """Yield Base images wherever they occur; caller stops after enough samples.

    TAR uses a forward stream, so compressed source is decompressed only as far as
    needed. File contents are read into bounded memory and never extracted.
    """
    if max_members is not None and max_members < 1:
        raise ValueError('max_members must be positive or None for no prefix limit')

    def eligible(name, size):
        path = PurePosixPath(name.replace('\\', '/'))
        return ('ccpd_base' in (part.lower() for part in path.parts[:-1])
                and path.suffix.lower() in IMAGE_SUFFIXES
                and 0 < size <= MAX_IMAGE_BYTES)

    diagnostics.update(members_scanned=0, scan_limit=max_members, stopped_at_limit=False,
                       scan_complete=False, member_path_examples=[], subsets_seen={},
                       first_base_member=None)

    def record_member(name, size):
        diagnostics['members_scanned'] += 1
        if len(diagnostics['member_path_examples']) < 10:
            diagnostics['member_path_examples'].append(name)
        path = PurePosixPath(name.replace('\\', '/'))
        subset = next((part.lower() for part in path.parts if part.lower().startswith('ccpd_')), None)
        if subset:
            seen = diagnostics['subsets_seen']
            seen[subset] = seen.get(subset, 0) + 1
        if diagnostics['members_scanned'] % 1000 == 0:
            print(f'{archive.name}: scanned {diagnostics["members_scanned"]} members; '
                  f'subsets seen: {list(diagnostics["subsets_seen"])}', flush=True)
        if eligible(name, size) and diagnostics['first_base_member'] is None:
            diagnostics['first_base_member'] = name
            print(f'Found first Base image at member {diagnostics["members_scanned"]}: {name}', flush=True)

    if archive.suffix.lower() == '.zip':
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                if max_members is not None and diagnostics['members_scanned'] >= max_members:
                    diagnostics['stopped_at_limit'] = True
                    break
                record_member(member.filename, member.file_size)
                if not member.is_dir() and eligible(member.filename, member.file_size):
                    with handle.open(member) as stream:
                        contents = stream.read(MAX_IMAGE_BYTES + 1)
                    if len(contents) <= MAX_IMAGE_BYTES:
                        yield member.filename, contents
            else:
                diagnostics['scan_complete'] = True
    else:
        with tarfile.open(archive, mode='r|*', bufsize=1024 * 1024) as handle:
            for member in handle:
                if max_members is not None and diagnostics['members_scanned'] >= max_members:
                    diagnostics['stopped_at_limit'] = True
                    break
                record_member(member.name, member.size)
                if member.isfile() and eligible(member.name, member.size):
                    stream = handle.extractfile(member)
                    if stream is not None:
                        with stream:
                            contents = stream.read(MAX_IMAGE_BYTES + 1)
                        if len(contents) <= MAX_IMAGE_BYTES:
                            yield member.name, contents
            else:
                diagnostics['scan_complete'] = True
