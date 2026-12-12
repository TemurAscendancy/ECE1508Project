import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "dqn"))
from heldout import check_test_pool, read_schedule


class HeldOutEndgamesTest(unittest.TestCase):
    def setUp(self):
        self.dev = [{"id": "001", "format": "doubles", "input_log": ">start seed1"}]
        self.test = [
            {"id": "001", "format": "doubles", "input_log": ">start seed2"},
            {"id": "002", "format": "doubles", "input_log": ">start seed3"},
        ]

    def test_detects_reused_replay_even_when_id_changes(self):
        renamed = dict(self.dev[0], id="999", input_log=">version new\r\n>start seed1")
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_test_pool([renamed], self.dev)
        # Independent collections can reuse an ID. Order affects seeded resets.
        self.assertNotEqual(check_test_pool(self.test, self.dev), check_test_pool(self.test[::-1], self.dev))

    def test_preserves_seeded_and_fixed_reset_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            schedule = Path(directory) / "schedule.csv"
            schedule.write_text("seed,record_id,side,reset_mode\n7,001,p1,seeded\n7,002,p2,fixed\n")
            self.assertEqual(read_schedule(schedule, self.test),
                             [(7, None), (7, {"index": 1, "side": "p2"})])
            schedule.write_text("seed,record_id,side\n7,003,p2\n")
            with self.assertRaisesRegex(ValueError, "checkpoint ID"):
                read_schedule(schedule, self.test)


if __name__ == "__main__":
    unittest.main()
