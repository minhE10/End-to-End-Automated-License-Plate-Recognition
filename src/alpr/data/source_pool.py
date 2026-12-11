"""Bounded, deterministic Base sampling from an archive with on-disk checkpoints."""
from __future__ import annotations

import hashlib
import heapq
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import zipfile

from .archive_preview import IMAGE_SUFFIXES, MAX_IMAGE_BYTES
from .charset import canonical_bytes

POOL_VERSION = 'base-bottom-k-sha256-seed42-v1'


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_bytes(canonical_bytes(value))
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class HashingReader:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        contents = self.handle.read(size)
        self.digest.update(contents)
        return contents


def build_source_pool(archive: Path, work: Path, pool_size: int = 10000,
                      headroom_bytes: int = 2 * 1024**3, checkpoint_every: int = 1000,
                      interrupt_after: int | None = None) -> dict:
    """Select the lowest seeded name hashes across ALL Base members, without full extraction.

    Completed stages are reused. Resuming a TAR.XZ scan must still decompress the
    earlier prefix; checkpoints preserve selection/files, not a seekable XZ offset.
    interrupt_after is a fault-injection hook for tests, not a notebook control.
    """
    archive, work = archive.resolve(), work.resolve()
    if not archive.is_file() or pool_size < 1 or checkpoint_every < 1:
        raise ValueError('archive, positive pool_size and checkpoint interval required')
    if archive.is_relative_to(work):
        raise ValueError('source archive must be outside the writable pool directory')
    identity = {'version': POOL_VERSION, 'archive': str(archive), 'size': archive.stat().st_size,
                'mtime_ns': archive.stat().st_mtime_ns, 'pool_size': pool_size, 'seed': 42}
    state_path = work / 'selection-state.json'
    if work.exists() and not state_path.exists():
        raise ValueError('pool directory already exists without its checkpoint; choose a fresh work directory')
    work.mkdir(parents=True, exist_ok=True)
    state = {'identity': identity, 'members_scanned': 0, 'base_images_seen': 0,
             'oversized_images': 0, 'selected': {}, 'complete': False}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('source/pool configuration changed; choose a new pool version directory')
        for record in state['selected'].values():
            path = (work / record['path']).resolve()
            if not path.is_relative_to(work) or not path.is_file() or sha256_file(path) != record['sha256']:
                raise ValueError('cached source pool file is missing or changed')
        if state['complete']:
            print('Reusing completed source pool; archive scan skipped.', flush=True)
            cached = json.loads((work / 'pool-manifest.json').read_text(encoding='utf-8'))
            expected_records = sorted(state['selected'].values(), key=lambda record: record['source_member'])
            if (cached['inventory'] != expected_records or
                    hashlib.sha256(canonical_bytes(cached['inventory'])).hexdigest() != cached['inventory_sha256']):
                raise ValueError('cached pool manifest differs from its checkpoint inventory')
            return cached
        print(f'Resuming selection after member {state["members_scanned"]}; '
              'TAR.XZ prefix must be decoded again, cached images are reused.', flush=True)
    else:
        atomic_json(state_path, state)
    selected = state['selected']
    heap = [(-int(record['priority'], 16), name) for name, record in selected.items()]
    heapq.heapify(heap)
    resume_member = state['members_scanned']

    def save_checkpoint():
        atomic_json(state_path, state)

    def consider(number, name, size, read_contents):
        if number <= resume_member:
            if number % 10000 == 0:
                print(f'Replaying compressed prefix: {number}/{resume_member} members', flush=True)
            return
        state['members_scanned'] = number
        normalized = name.replace('\\', '/')
        member_path = PurePosixPath(normalized)
        eligible = ('ccpd_base' in [part.lower() for part in member_path.parts[:-1]]
                    and member_path.suffix.lower() in IMAGE_SUFFIXES)
        if eligible:
            state['base_images_seen'] += 1
            if size > MAX_IMAGE_BYTES or size <= 0:
                state['oversized_images'] += 1
            else:
                priority = hashlib.sha256(('42\n' + normalized).encode('utf-8')).hexdigest()
                wanted = len(heap) < pool_size or int(priority, 16) < -heap[0][0]
                if normalized in selected:
                    raise ValueError(f'duplicate selected archive member name: {normalized}')
                if wanted:
                    if shutil.disk_usage(work).free < headroom_bytes + size:
                        save_checkpoint()
                        raise ValueError('insufficient free workspace; checkpoint saved, source is untouched')
                    contents = read_contents()
                    if len(contents) != size:
                        raise ValueError(f'archive member size mismatch: {normalized}')
                    # Archive names never control the output path. Keep basename for the parser.
                    basename = member_path.name
                    if ':' in basename or basename in {'.', '..'}:
                        raise ValueError('unsafe source basename')
                    relative = PurePosixPath('ccpd_base', priority[:32], basename).as_posix()
                    target = (work / relative).resolve()
                    if not target.is_relative_to(work / 'ccpd_base'):
                        raise ValueError('pool path escaped workspace')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256(contents).hexdigest()
                    if not target.exists() or sha256_file(target) != digest:
                        temporary = target.with_name(target.name + '.partial')
                        temporary.write_bytes(contents)
                        temporary.replace(target)
                    if len(heap) == pool_size:
                        _, previous = heapq.heappop(heap)
                        selected.pop(previous)
                    selected[normalized] = {'path': relative, 'source_member': normalized,
                                            'sha256': digest, 'size_bytes': size, 'priority': priority}
                    heapq.heappush(heap, (-int(priority, 16), normalized))
        if number % checkpoint_every == 0:
            save_checkpoint()
            print(f'Archive members: {number}; Base images: {state["base_images_seen"]}; '
                  f'pool retained: {len(selected)}/{pool_size}', flush=True)
        if interrupt_after is not None and number >= interrupt_after:
            save_checkpoint()
            raise InterruptedError('injected interruption after checkpoint')

    digest = None
    try:
        if archive.suffix.lower() == '.zip':
            with zipfile.ZipFile(archive) as handle:
                for number, member in enumerate(handle.infolist(), 1):
                    if member.is_dir():
                        consider(number, member.filename, 0, lambda: b'')
                    else:
                        consider(number, member.filename, member.file_size, lambda m=member: handle.read(m))
            digest = sha256_file(archive)
        else:
            with archive.open('rb') as raw:
                reader = HashingReader(raw)
                with tarfile.open(fileobj=reader, mode='r|*', bufsize=1024 * 1024) as handle:
                    for number, member in enumerate(handle, 1):
                        if member.isfile():
                            def read_member(m=member):
                                stream = handle.extractfile(m)
                                if stream is None:
                                    raise ValueError('missing archive member stream')
                                with stream:
                                    return stream.read(MAX_IMAGE_BYTES + 1)
                            consider(number, member.name, member.size, read_member)
                        else:
                            consider(number, member.name, 0, lambda: b'')
                # Include compressed footer/padding that tar parsing may not consume.
                while reader.read(1024 * 1024):
                    pass
                digest = reader.digest.hexdigest()
    except BaseException:
        save_checkpoint()
        raise
    if len(selected) < pool_size:
        save_checkpoint()
        raise ValueError(f'archive contains only {len(selected)} eligible pool images, requested {pool_size}')
    records = sorted(selected.values(), key=lambda record: record['source_member'])
    result = {'pool_version': POOL_VERSION, 'seed': 42, 'pool_size': pool_size,
              'archive_sha256': digest, 'archive_size_bytes': archive.stat().st_size,
              'members_scanned': state['members_scanned'], 'base_images_seen': state['base_images_seen'],
              'oversized_images': state['oversized_images'], 'archive_traversal_complete': True,
              'inventory_sha256': hashlib.sha256(canonical_bytes(records)).hexdigest(),
              'inventory': records,
              'upstream_byte_identity': 'NOT_VERIFIED; measured hash identifies this Kaggle archive'}
    atomic_json(work / 'pool-manifest.json', result)
    # Pin the final selection before removing superseded cache files. An interrupt
    # during cleanup must never leave an older checkpoint pointing at deleted files.
    save_checkpoint()
    # All removals are generated image files under this pool, after completion is durable.
    keep = {record['path'] for record in records}
    for path in (work / 'ccpd_base').rglob('*'):
        relative = path.relative_to(work).as_posix()
        parts = path.relative_to(work / 'ccpd_base').parts
        if (path.is_file() and relative not in keep and len(parts) == 2
                and re.fullmatch(r'[a-f0-9]{32}', parts[0])
                and path.suffix.lower() in IMAGE_SUFFIXES):
            resolved = path.resolve()
            if not resolved.is_relative_to(work / 'ccpd_base'):
                raise ValueError('cleanup path escaped generated pool')
            resolved.unlink()
    state['complete'] = True
    save_checkpoint()
    print(f'Source pool complete: {len(records)} images; archive SHA256 {digest}', flush=True)
    return result
