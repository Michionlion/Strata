import unittest
from os import utime
from pathlib import Path
from tempfile import TemporaryDirectory

from serve.disk_conversations import DiskConversations
from serve.server_parts.engines import SessionRefused


class Engine:
    gen = 1
    max_context = 8192

    def __init__(self):
        self.last = {}
        self.actions = []

    def alive(self):
        return True

    def session_file(self, action, path, *, max_bytes=None):
        self.actions.append(action)
        if action == "save":
            Path(path).write_bytes(bytes(600_000))
        return {"tokens": 128, "bytes": 600_000, "ms": 0}


class DiskConversationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.engine = Engine()
        self.directory = directory.name
        self.a = list(range(100, 228))
        self.b = list(range(1000, 1128))

    def complete(self, cache, prompt):
        previous = self.engine.last
        self.engine.last = {"prompt_tokens": len(prompt), "finish": "stop"}
        cache.record(self.engine, prompt, previous)

    def test_automatic_save_leaves_room_for_token_index(self):
        cache = DiskConversations(self.directory, 1, 64)
        self.complete(cache, self.a)
        session_bytes = 600_000
        index_bytes = len(cache.live.tobytes())
        cache.budget = session_bytes + index_bytes

        def save(action, path, *, max_bytes):
            self.assertEqual(max_bytes, session_bytes)
            return Engine.session_file(self.engine, action, path)

        self.engine.session_file = save
        cache.save(self.engine)
        self.assertEqual(sum(p.stat().st_size for p in Path(self.directory).iterdir()), cache.budget)
        self.complete(cache, self.b)
        cache.budget = index_bytes
        cache.save(self.engine)
        self.assertEqual(self.engine.actions, ["save"])

        # Older engines write first. Recheck the reported size and remove only the unpublished new file.
        del self.engine.session_file
        before = set(Path(self.directory).iterdir())
        cache.budget = session_bytes + index_bytes - 1
        cache.save(self.engine)
        self.assertEqual(self.engine.actions, ["save", "save"])
        self.assertEqual(set(Path(self.directory).iterdir()), before)

    def test_alternating_threads_and_restart(self):
        cache = DiskConversations(self.directory, 2, 64)
        self.complete(cache, self.a)
        cache.prepare(self.engine, self.a + [1])
        self.assertEqual(self.engine.actions, [])
        cache.prepare(self.engine, self.b)
        self.complete(cache, self.b)
        cache.prepare(self.engine, self.a + [3])
        self.assertEqual(self.engine.actions, ["save", "save", "restore"])
        self.assertEqual(len(list(Path(self.directory).glob("*.bin"))), 2)
        cache = DiskConversations(self.directory, 2, 64)
        cache.prepare(self.engine, self.b + [3])
        self.assertEqual(self.engine.actions[-1], "restore")

    def test_evicts_old_snapshot_under_byte_budget(self):
        cache = DiskConversations(self.directory, 1, 64)
        self.complete(cache, self.a)
        cache.prepare(self.engine, self.b)
        self.complete(cache, self.b)
        cache.save(self.engine)
        self.assertEqual(len(list(Path(self.directory).glob("*.bin"))), 1)
        cache = DiskConversations(self.directory, 1, 64)
        cache.prepare(self.engine, self.a)
        self.assertEqual(self.engine.actions, ["save", "save"])
        cache.prepare(self.engine, self.b)
        self.assertEqual(self.engine.actions[-1], "restore")

    def test_switch_restores_before_evicting_the_requested_snapshot(self):
        cache = DiskConversations(self.directory, 1, 64)
        self.complete(cache, self.a)
        cache.prepare(self.engine, self.b)
        self.complete(cache, self.b)
        cache.prepare(self.engine, self.a)
        self.assertEqual(self.engine.actions, ["save", "save", "restore"])
        self.assertEqual(len(list(Path(self.directory).glob("*.bin"))), 1)

        self.complete(cache, self.a)
        cache.prepare(self.engine, self.b)
        self.assertEqual(self.engine.actions[-2:], ["save", "restore"])
        self.assertEqual(len(list(Path(self.directory).glob("*.bin"))), 1)

    def test_preserves_distinct_branches_that_share_a_long_prefix(self):
        cache = DiskConversations(self.directory, 2, 64)
        edited = self.a[:-1] + [500]
        self.complete(cache, self.a)
        cache.prepare(self.engine, edited)
        self.assertEqual(self.engine.actions, ["save"])
        self.complete(cache, edited)
        cache.prepare(self.engine, self.a + [1])
        self.assertEqual(self.engine.actions, ["save", "save", "restore"])
        self.assertEqual(len(list(Path(self.directory).glob("*.bin"))), 2)

    def test_invalid_snapshot_is_discarded(self):
        cache = DiskConversations(self.directory, 2, 64)
        self.complete(cache, self.a)
        cache.save(self.engine)

        def refuse(action, path):
            raise SessionRefused("invalid", "model changed")

        self.engine.session_file = refuse
        self.engine.gen += 1
        cache.prepare(self.engine, self.a)
        self.assertEqual(list(Path(self.directory).iterdir()), [])

    def test_reopen_enforces_smaller_budget_before_any_request(self):
        cache = DiskConversations(self.directory, 2, 64)
        self.complete(cache, self.a)
        cache.save(self.engine)
        oldest, = Path(self.directory).glob("*.tokens")
        utime(oldest, (1, 1))
        self.complete(cache, self.b)
        cache.save(self.engine)

        cache = DiskConversations(self.directory, 1, 64)
        self.assertFalse(oldest.exists())
        self.assertFalse(oldest.with_suffix(".bin").exists())
        cache.prepare(self.engine, self.b)
        self.assertEqual(self.engine.actions, ["save", "save", "restore"])

    def test_shorter_prefix_can_restore_an_edited_continuation(self):
        cache = DiskConversations(self.directory, 2, 64)
        self.complete(cache, self.a[:-1])
        cache.save(self.engine)
        self.complete(cache, self.a)
        cache.save(self.engine)

        cache = DiskConversations(self.directory, 2, 64)
        cache.prepare(self.engine, self.a[:-1] + [900])
        self.assertEqual(self.engine.actions, ["save", "save", "restore"])

    def test_replacing_a_duplicate_keeps_an_older_unrelated_snapshot(self):
        cache = DiskConversations(self.directory, 2, 64)
        self.complete(cache, self.a)
        cache.save(self.engine)
        oldest, = Path(self.directory).glob("*.tokens")
        utime(oldest, (1, 1))
        self.complete(cache, self.a[1:])
        cache.save(self.engine)
        self.complete(cache, self.b)
        cache.save(self.engine)
        self.complete(cache, self.b)
        cache.save(self.engine)
        self.assertEqual(len(list(Path(self.directory).glob("*.tokens"))), 3)
        self.assertTrue(oldest.exists())
