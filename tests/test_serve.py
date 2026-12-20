"""scripts/serve.sh with a stand-in llama-server that prints its arguments: no model, no GPU."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SERVE = Path(__file__).resolve().parent.parent / "scripts" / "serve.sh"
# shutil.which follows PATH; on Windows a bare "bash" from a subprocess can resolve to WSL's launcher.
BASH = shutil.which("bash")


class ServeTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(BASH, "bash is needed to test scripts/serve.sh")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "scripts").mkdir()
        shutil.copy(SERVE, self.root / "scripts" / "serve.sh")
        fake = self.root / ".bin" / "vulkan" / "llama-server.exe"
        fake.parent.mkdir(parents=True)
        fake.write_bytes(b'#!/usr/bin/env bash\nprintf \'%s\\n\' "$@"\n')
        fake.chmod(0o755)

    def run_serve(self, *args, **env):
        environ = {k: v for k, v in os.environ.items() if k not in ("SLOT_DIR", "PORT", "N_CPU_MOE")}
        return subprocess.run([BASH, "scripts/serve.sh", *args], cwd=self.root, env={**environ, **env},
                              capture_output=True, text=True, timeout=60)

    def serve(self, *args, **env):
        result = self.run_serve(*args, **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()

    def test_default_launch_has_no_disk_cache(self):
        argv = self.serve()
        self.assertNotIn("--slot-save-path", argv)
        self.assertNotIn("--swa-full", argv)
        self.assertEqual(argv[argv.index("-ctk") + 1], "q8_0")
        self.assertEqual(argv[argv.index("--port") + 1], "8081")
        self.assertFalse((self.root / ".slots").exists())

    def test_slot_dir_adds_the_save_path_and_full_window(self):
        slots = str(self.root / "kv cache" / "slots")  # a space, and a folder that does not exist yet
        argv = self.serve(SLOT_DIR=slots)
        self.assertEqual(argv[argv.index("--slot-save-path") + 1], slots)
        self.assertIn("--swa-full", argv)
        self.assertTrue(Path(slots).is_dir())

    def test_empty_slot_dir_means_off(self):
        argv = self.serve(SLOT_DIR="")
        self.assertNotIn("--slot-save-path", argv)
        self.assertNotIn("--swa-full", argv)

    def test_slot_dir_starting_with_a_dash_is_a_folder(self):
        argv = self.serve(SLOT_DIR="-slots")
        self.assertEqual(argv[argv.index("--slot-save-path") + 1], "-slots")
        self.assertTrue((self.root / "-slots").is_dir())

    def test_extra_arguments_still_come_last(self):
        argv = self.serve("--verbose", SLOT_DIR=str(self.root / ".slots"), PORT="8090")
        self.assertEqual(argv[-1], "--verbose")
        self.assertEqual(argv[argv.index("--port") + 1], "8090")

    def test_the_server_listens_on_loopback(self):
        argv = self.serve()
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")

    def test_a_host_argument_is_refused_before_anything_starts(self):
        slots = self.root / "slots"
        for args in (["--host", "0.0.0.0"], ["--host=0.0.0.0"], ["--verbose", "--host", "::"]):
            with self.subTest(args=args):
                result = self.run_serve(*args, SLOT_DIR=str(slots))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--host", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertFalse(slots.exists())

    def test_other_launch_settings_can_still_be_overridden(self):
        argv = self.serve("-dev", "Vulkan1", "--port", "8090")
        self.assertEqual(argv[-4:], ["-dev", "Vulkan1", "--port", "8090"])


if __name__ == "__main__":
    unittest.main()
