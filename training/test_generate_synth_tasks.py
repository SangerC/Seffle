import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class ReviewTrainingTests(unittest.TestCase):
    def test_documented_sample_has_distinct_bug_and_clean_pairs(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "tasks.json"
            command = [
                sys.executable,
                str(Path(__file__).with_name("generate_synth_tasks.py")),
                "--out",
                str(output),
                "--count",
                "40",
            ]
            subprocess.run(command, check=True)
            original = output.read_bytes()
            subprocess.run(command, check=True)
            self.assertEqual(output.read_bytes(), original)
            tasks = json.loads(original)["tasks"]
        self.assertEqual(len(tasks), 40)
        self.assertEqual(len({task["id"] for task in tasks}), 40)
        reviews = [task for task in tasks if "expected_findings" in task]
        self.assertEqual(len(reviews), 10)
        self.assertEqual(len({t["setup_files"]["changes.diff"] for t in reviews}), 10)
        pairs: dict[str, set[bool]] = {}
        for task in reviews:
            files = task["setup_files"]
            path = next(name for name in files if name.endswith(".py"))
            clean = task["is_clean_control"]
            pairs.setdefault(path, set()).add(clean)
            self.assertEqual(
                [f["file"] for f in task["expected_findings"]], [] if clean else [path]
            )
            patch = files["changes.diff"].splitlines(keepends=True)
            self.assertEqual(patch[2], f"+++ b/{path}\n")
            self.assertEqual(
                "".join(line[1:] for line in patch[4:] if line[0] in " +"), files[path]
            )
            compile(files[path], path, "exec")
        self.assertEqual(len(pairs), 5)
        self.assertTrue(all(flags == {False, True} for flags in pairs.values()))
