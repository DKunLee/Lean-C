"""M4 write-ahead journals, immutable metadata and single-writer leases."""

import errno
import hashlib
import json
import os
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


class SharedFailure(RuntimeError):
    """A shared resource or frozen input is unusable. Stop the experiment."""


class Incompatible(SharedFailure, ValueError):
    """Do not overwrite an incompatible experiment or guess at recovery."""


def ordered_jobs(fn, items, workers):
    """Keep at most two waves in flight so interrupts cannot enqueue an entire split."""
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in items:
            pending.append(pool.submit(fn, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def transient(exc):
    return isinstance(exc, OSError) and exc.errno in {
        errno.EIO,
        errno.ETIMEDOUT,
        errno.ESTALE,
        errno.EAGAIN,
        errno.ECONNRESET,
        errno.ENOTCONN,
        errno.EBUSY,
    }


def retry_io(operation):
    for attempt in range(3):
        try:
            return operation()
        except OSError as exc:
            if not transient(exc) or attempt == 2:
                raise
            print(f"Transient storage error ({exc.errno}), retrying", flush=True)
            time.sleep(2**attempt)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path: Path) -> str:
    def read():
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    return retry_io(read)


def atomic(path, data):
    """Never truncate the last good published copy."""

    def write():
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    retry_io(write)


def save(path, value):
    atomic(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def read_json(path):
    return retry_io(lambda: json.loads(path.read_bytes()))


def freeze_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise Incompatible(
                f"Inputs changed at {path}. Restore the frozen inputs or use a new run ID."
            )
    else:
        save(path, value)


@contextmanager
def writer(folder, name, *, stale_seconds=180):
    """Atomic mkdir and owner heartbeat, including on mounts without flock support."""
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / f".{name}.lock"
    token = uuid.uuid4().hex
    try:
        lock.mkdir()
    except FileExistsError:
        owner = lock / "owner"
        stamp = (owner if owner.exists() else lock).stat().st_mtime
        if name == "supervisor" and time.time() - stamp < stale_seconds:
            print("Checking the previous runtime heartbeat before resuming.", flush=True)
            while time.time() - stamp < stale_seconds:
                time.sleep(min(10, max(1, stale_seconds - (time.time() - stamp))))
                if not lock.exists() or (owner if owner.exists() else lock).stat().st_mtime > stamp:
                    break
        if time.time() - stamp < stale_seconds:
            raise SharedFailure(
                f"Writer already active at {lock}. After a crash wait three minutes and resume."
            ) from None
        lock.rename(folder / f".{name}.stale-{token}")
        lock.mkdir()
    owner = lock / "owner"
    owner.write_text(token)
    stop = threading.Event()
    errors = []

    def heartbeat():
        while not stop.wait(30):
            try:
                if retry_io(owner.read_text) != token:
                    raise SharedFailure(f"Lost lease {lock}")
                retry_io(lambda: owner.write_text(token))
            except (OSError, SharedFailure) as exc:
                errors.append(exc)
                break

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
        if errors:
            raise SharedFailure(f"Lease failed for {folder}") from errors[0]
    finally:
        stop.set()
        thread.join()
        if owner.exists() and owner.read_text() == token:
            owner.unlink()
            lock.rmdir()


class Journal:
    """Each line is bound to a run, position and payload. Retain one pending append.

    If a process dies during append, complete only a byte-exact prefix of that
    authenticated pending line. All other corruption is fatal, including valid
    JSON from another run. Sync a full program at a time.
    """

    def __init__(self, path, binding):
        self.path = path
        self.pending = path.with_suffix(".pending")
        self.binding = fingerprint([binding, path.name])
        self.rows = []
        self.offset = 0
        raw = retry_io(path.read_bytes) if path.exists() else b""
        if self.pending.exists():
            item = read_json(self.pending)
            offset, line = item["offset"], item["line"].encode()
            if item["digest"] != fingerprint([self.binding, offset, item["line"]]):
                raise Incompatible(f"Invalid pending append {self.pending}")
            if len(raw) < offset or not line.startswith(raw[offset:]):
                raise Incompatible(f"Changed generation cache or invalid journal tail: {path}")
            if len(raw) < offset + len(line):
                print(f"Completing interrupted append at {path}:{offset}")
                raw = raw[:offset] + line
                atomic(path, raw)
        if raw and not raw.endswith(b"\n"):
            raise Incompatible(f"Unverified incomplete tail at {path}")
        for line in raw.splitlines(keepends=True):
            row = json.loads(line)
            checksum = row.pop("_sha256", None)
            if checksum != self._checksum(row):
                raise Incompatible(f"Journal checksum mismatch at {path}:{self.offset}")
            self.rows.append(row)
            self.offset += len(line)

    def _checksum(self, row):
        return fingerprint([self.binding, len(self.rows), self.offset, row])

    def append(self, row):
        line = encoded(dict(row, _sha256=self._checksum(row))) + b"\n"
        offset = self.offset
        save(
            self.pending,
            {
                "line": line.decode(),
                "offset": offset,
                "digest": fingerprint([self.binding, offset, line.decode()]),
            },
        )

        def finish():
            with self.path.open("a+b") as handle:
                handle.seek(0, 2)
                if handle.tell() < offset:
                    raise Incompatible(f"Truncated journal {self.path}")
                handle.seek(offset)
                tail = handle.read()
                if not line.startswith(tail):
                    raise Incompatible(f"Concurrent change to {self.path}")
                handle.write(line[len(tail) :])
                handle.flush()
                os.fsync(handle.fileno())

        retry_io(finish)
        self.rows.append(row)
        self.offset += len(line)
