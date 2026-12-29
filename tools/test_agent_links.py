"""Exercise navigation on a temporary, self-contained Markdown project."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from check_agent_links import ART, HANDOFF, MAP, REQUIRED, RUN


class NavigationTest(unittest.TestCase):
    def test_links_and_failures(self):
        checker = Path(__file__).with_name("check_agent_links.py")
        with tempfile.TemporaryDirectory() as tmp:
            working = Path(tmp)
            for relative in REQUIRED | {MAP}:
                f = working / relative
                f.parent.mkdir(parents=True, exist_ok=True)
                targets = REQUIRED if relative == MAP else {RUN: [MAP], ART: [HANDOFF], HANDOFF: [MAP]}.get(relative, [])
                f.write_text("".join(f"[page]({os.path.relpath(t, relative.parent)})\n" for t in sorted(targets)),
                             encoding="utf-8")
            readme = working / "README.md"
            doc = working / "Тест (черновик).md"
            doc.write_text("# Разбор идеи\n# Разбор идеи\n", encoding="utf-8")
            sample = ('[one](Тест%20(черновик).md#разбор-идеи)\n'
                      '[two](<Тест (черновик).md#разбор-идеи-1> "заголовок")\n'
                      '[external](https://example.invalid/path)\n'
                      '`[ignored](missing-code.md)`\n'
                      '```md\n[ignored](missing-fenced.md)\n```\n')
            def run():
                return subprocess.run([sys.executable, str(checker), "--root", tmp],
                                      capture_output=True, text=True, check=False)
            readme.write_text(sample, encoding="utf-8")
            good = run()
            self.assertEqual(good.returncode, 0, good.stdout)
            self.assertIn("map targets: 12/12", good.stdout)
            readme.write_text(sample + '[broken](not-there.md)\n[anchor](Тест%20(черновик).md#bad)\n',
                              encoding="utf-8")
            bad = run()
            self.assertNotEqual(bad.returncode, 0, bad.stdout)
            self.assertIn("README.md:8: missing or outside repository: not-there.md", bad.stdout)
            self.assertIn("README.md:9: missing anchor:", bad.stdout)
            self.assertIn("broken links: 2", bad.stdout)
            readme.write_text(sample, encoding="utf-8")
            (working / ART).write_text("# Role\n", encoding="utf-8")
            bad_route = run()
            self.assertNotEqual(bad_route.returncode, 0)
            self.assertIn("required direct handoff missing:", bad_route.stdout)
            self.assertIn("broken links: 0", bad_route.stdout)


if __name__ == "__main__":
    unittest.main()
