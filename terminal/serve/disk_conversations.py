"""Bounded SSD parking for an engine with a single live session and session files."""
from array import array
from dataclasses import dataclass
from os import utime
from pathlib import Path
import re
from uuid import uuid4

from serve.server_parts.engines import EngineDied, SessionRefused


def common_prefix(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


@dataclass(frozen=True)
class Snapshot:
    tokens: Path
    session: Path
    size: int
    token_bytes: int
    used_at: float


class DiskConversations:
    def __init__(self, directory: str, budget_mib: int, min_tokens: int):
        self.directory = Path(directory)
        self.budget = budget_mib << 20
        self.min_tokens = min_tokens
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # This directory belongs to one server. The token index is the publish marker.
        for file in self.directory.iterdir():
            if re.fullmatch(r'[a-f0-9]{32}\.tmp', file.name) or (
                    re.fullmatch(r'[a-f0-9]{32}\.bin', file.name)
                    and not file.with_suffix(".tokens").is_file()):
                file.unlink(missing_ok=True)
        self._prune()
        self.generation = None
        self.live = ()
        self.dirty = False

    def _snapshots(self):
        for tokens in self.directory.glob("*.tokens"):
            if not re.fullmatch(r"[a-f0-9]{32}", tokens.stem):
                continue
            session = tokens.with_suffix(".bin")
            try:
                index = tokens.stat()
                size = session.stat().st_size + index.st_size
                yield Snapshot(tokens, session, size, index.st_size, index.st_mtime)
            except FileNotFoundError:
                continue

    @staticmethod
    def _tokens(snapshot, max_context):
        limit = array("I").itemsize * max_context
        with snapshot.tokens.open("rb") as file:
            data = file.read(limit + 1)
        ids = array("I")
        if len(data) > limit or len(data) % ids.itemsize:
            return ids
        ids.frombytes(data)
        return ids

    @staticmethod
    def _remove(snapshot):
        snapshot.tokens.unlink(missing_ok=True)
        snapshot.session.unlink(missing_ok=True)

    def _reset_if_restarted(self, engine):
        if self.generation != engine.gen:
            self.generation = engine.gen
            self.live = ()
            self.dirty = False

    def save(self, engine):
        tokens = self._publish(engine)
        if tokens is not None:
            self._prune(tokens, self.live)

    def _publish(self, engine):
        self._reset_if_restarted(engine)
        if not self.dirty or len(self.live) < self.min_tokens or not engine.alive():
            return
        tokens = self.directory / (uuid4().hex + ".tokens")
        session = tokens.with_suffix(".bin")
        temporary = tokens.with_suffix(".tmp")
        try:
            max_bytes = self.budget - len(self.live) * self.live.itemsize
            if max_bytes <= 0:
                return
            result = engine.session_file("save", str(session), max_bytes=max_bytes)
            if result["tokens"] < len(self.live) or result["bytes"] > max_bytes:
                return
            temporary.write_bytes(self.live.tobytes())
            temporary.replace(tokens)
            self.dirty = False
            print(f"[strata] SSD conversation cache saved {result['tokens']} tokens", flush=True)
            return tokens
        except (OSError, SessionRefused) as exc:
            print(f"[strata] SSD conversation cache save skipped: {exc}", flush=True)
        finally:
            try:
                temporary.unlink(missing_ok=True)
                if not tokens.is_file():
                    session.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[strata] SSD conversation cache cleanup: {exc}", flush=True)

    def _prune(self, tokens=None, live=None):
        try:
            available = []
            total = 0
            for entry in self._snapshots():
                # A shorter prefix can serve another continuation. Only an identical index is redundant.
                if (entry.tokens != tokens and live is not None and entry.token_bytes == len(live) * live.itemsize
                        and self._tokens(entry, len(live)) == live):
                    self._remove(entry)
                    continue
                total += entry.size
                if entry.tokens != tokens:
                    available.append(entry)
            for entry in sorted(available, key=lambda entry: entry.used_at):
                if total <= self.budget:
                    break
                self._remove(entry)
                total -= entry.size
        except OSError as exc:
            print(f"[strata] SSD conversation cache eviction skipped: {exc}", flush=True)

    def prepare(self, engine, ids):
        self._reset_if_restarted(engine)
        live_match = common_prefix(self.live, ids)
        if live_match >= self.min_tokens and live_match == len(self.live):
            return

        # Keep the incoming snapshot available until restore has attempted to read it.
        parked_live = self.live
        parked = self._publish(engine)
        best = None
        best_match = max(live_match, self.min_tokens - 1)
        try:
            for entry in self._snapshots():
                old = self._tokens(entry, engine.max_context)
                match = common_prefix(old, ids)
                if match > best_match and match == len(old):
                    best, best_match = entry, match
            if best is not None:
                try:
                    result = engine.session_file("restore", str(best.session))
                except EngineDied:
                    # A restore can fail after mutating device state. Discard its file
                    # and let the caller restart the engine before generating.
                    try:
                        self._remove(best)
                    except OSError:
                        pass
                    raise
                except SessionRefused as exc:
                    if exc.kind in ("invalid", "io"):
                        self._remove(best)
                    print(f"[strata] SSD conversation cache restore skipped: {exc}", flush=True)
                    return
                # A successful restore changes the engine's live state even if the following request fails.
                self.live = ()
                self.dirty = False
                utime(best.tokens)
                print(f"[strata] SSD conversation cache restored {result['tokens']} tokens", flush=True)
        except OSError as exc:
            print(f"[strata] SSD conversation cache lookup skipped: {exc}", flush=True)
        finally:
            if parked is not None:
                self._prune(parked, parked_live)

    def record(self, engine, ids, previous):
        self._reset_if_restarted(engine)
        if (ids and engine.last is not previous and engine.last.get("prompt_tokens", 0) >= len(ids)
                and engine.last.get("finish") not in ("nonfinite", "error")):
            self.live = array("I", ids)
            self.dirty = True
        else:
            self.live = ()
            self.dirty = False
