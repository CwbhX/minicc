#!/usr/bin/env python3
"""Regression tests for mirror CLI failures, capacity detection and builds."""

import contextlib
import fcntl
import io
import os
from pathlib import Path
import runpy
import select
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest import mock


TOOL = Path(__file__).resolve().parents[1] / "contrib" / "minicc"


class MirrorTestStatus(unittest.TestCase):
    def run_test_command(self, results, no_compare=False):
        namespace = runpy.run_path(str(Path(__file__).resolve().parents[1]
                                      / "contrib" / "minicc"))
        command = namespace["cmd_test"]
        globals_ = command.__globals__
        helper = types.SimpleNamespace(ssh="helper", addr="localhost", port=3634)
        cfg = types.SimpleNamespace(build_dir=".", helpers=[helper], roots=[],
                                    full_env=lambda: {}, distcc=lambda: "distcc")
        args = types.SimpleNamespace(build_dir=None, match=None, seed=1,
                                     count=100, helper=None, no_compare=no_compare)
        # Each result is one job: distributed status/stderr/object and local
        # status/stderr/object. Successful subprocesses create real objects so
        # the production comparison and cleanup code run unchanged.
        queue = []
        for remote, local in results:
            queue.append(remote)
            if not no_compare and remote[0] == 0:
                queue.append(local)

        def run(argv, **kwargs):
            status, stderr, contents = queue.pop(0)
            if status == 0:
                Path(argv[argv.index("-o") + 1]).write_bytes(contents)
            if not kwargs.get("text"):
                stderr = stderr.encode()
            return subprocess.CompletedProcess(argv, status, stderr=stderr)

        entries = [(os.getcwd(), "file%d.c" % i,
                    ["cc", "-c", "file%d.c" % i, "-o", "original.o"])
                   for i in range(len(results))]
        output = io.StringIO()
        with mock.patch.dict(globals_, load_config=lambda _: cfg,
                             compile_entries=lambda _: entries,
                             port_open=lambda *_: True), \
                mock.patch.object(subprocess, "run", side_effect=run), \
                contextlib.redirect_stdout(output), \
                contextlib.redirect_stderr(output):
            try:
                command(args)
                status = 0
            except SystemExit as exc:
                status = exc.code
        self.assertEqual(queue, [])
        return status, output.getvalue()

    def test_distcc_failure_without_diagnostics(self):
        status, output = self.run_test_command([((7, "", b""), None)])
        self.assertEqual(status, 1)
        self.assertIn("status 7 (no diagnostics)", output)
        self.assertIn("1 distcc compile(s) failed", output)
        self.assertNotIn("Some jobs compiled successfully using classic distcc", output)

    def test_no_compare_failure(self):
        status, output = self.run_test_command(
            [((1, "error: remote failure\n", b""), None)], no_compare=True)
        self.assertEqual(status, 1)
        self.assertIn("error: remote failure", output)

    def test_local_failure_with_and_without_diagnostics(self):
        for stderr in ("", "error: local failure\n"):
            with self.subTest(stderr=stderr):
                status, output = self.run_test_command(
                    [((0, "compiled in the mirror on helper", b"object"),
                      (2, stderr, b""))])
                self.assertEqual(status, 1)
                self.assertIn("LOCAL COMPILE FAILED", output)
                self.assertIn("1 local comparison compile(s) failed", output)
                self.assertNotIn("identical", output)
                self.assertIn(stderr.strip() or "status 2 (no diagnostics)", output)

    def test_mixed_failures_are_all_counted(self):
        status, output = self.run_test_command([
            ((1, "failure", b""), None),
            ((0, "compiled in the mirror on helper", b"a"), (1, "", b"")),
            ((0, "compiled in the mirror on helper", b"a"), (0, "", b"b")),
        ])
        self.assertEqual(status, 1)
        self.assertIn("1 distcc compile(s) failed", output)
        self.assertIn("1 local comparison compile(s) failed", output)
        self.assertIn("1 object(s) differ", output)
        self.assertNotIn("Some jobs compiled successfully using classic distcc", output)

    def test_successful_fallback_and_identical_comparison(self):
        status, output = self.run_test_command(
            [((0, "", b"object"), (0, "", b"object"))])
        self.assertEqual(status, 0)
        self.assertIn("identical", output)
        self.assertIn("Some jobs compiled successfully using classic distcc", output)

    def test_successful_no_compare(self):
        status, _ = self.run_test_command(
            [((0, "compiled in the mirror on helper", b"object"), None)],
            no_compare=True)
        self.assertEqual(status, 0)


class MirrorCapacity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="distcc-capacity-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "build").mkdir()
        self.path = self.root / "project.conf"
        self.namespace = runpy.run_path(str(TOOL))
        self.command = self.namespace["cmd_init"]
        self.globals = self.command.__globals__

    def init(self, main_cores=8, remote_cores="20", local_jobs=None,
             helper="render-node", client_addr="", launcher=None,
             settings=()):
        args = types.SimpleNamespace(
            root=str(self.root), build="build", name="project", force=True,
            helper=[helper], port=None, local_jobs=local_jobs,
            client_addr=client_addr, exclude=[], extra=[], prefix=None,
            set=list(settings))
        reply = "ncpu=%s\nclient=198.51.100.1\n" % remote_cores
        response = subprocess.CompletedProcess([], 0, reply, "")
        output = io.StringIO()
        with mock.patch.dict(self.globals,
                             config_path_for=lambda _: str(self.path),
                             ssh_hostname=lambda _: "198.51.100.2",
                             cmake_launcher=lambda _: launcher), \
                mock.patch.object(os, "cpu_count", return_value=main_cores), \
                mock.patch.dict(self.globals, remote=mock.Mock(
                    return_value=response)), \
                contextlib.redirect_stdout(output), \
                contextlib.redirect_stderr(output):
            remote = self.globals["remote"]
            try:
                self.command(args)
                status = 0
            except SystemExit as exc:
                status = exc.code
        return status, output.getvalue(), remote

    def test_unequal_machines_detect_independent_budgets(self):
        for main, remote in ((8, 20), (20, 4), (1, 1)):
            with self.subTest(main=main, remote=remote):
                status, output, probe = self.init(main, str(remote))
                self.assertEqual(status, 0, output)
                config = self.namespace["Config"](str(self.path))
                self.assertEqual(config.local_jobs, main + 2)
                self.assertEqual(config.helpers[0].jobs, remote + 2)
                self.assertEqual(config.total_jobs(), main + remote + 4)
                self.assertEqual(config.env()["DISTCC_HOSTS"],
                                 "198.51.100.2:3634/%d,mirror localhost/%d"
                                 % (remote + 2, main + 2))
                self.assertIn("main Mac: %d slots" % (main + 2), output)
                self.assertIn("remote Mac render-node", output)
                self.assertIn("combined build budget: %d jobs"
                              % (main + remote + 4), output)
                self.assertEqual(probe.call_args.args[1], "render-node")

    def test_explicit_slot_overrides_need_no_core_detection(self):
        status, output, probe = self.init(
            main_cores=None, remote_cores="", local_jobs=5,
            helper="other-computer=198.51.100.2/7",
            client_addr="198.51.100.1")
        self.assertEqual(status, 0, output)
        probe.assert_not_called()
        config = self.namespace["Config"](str(self.path))
        self.assertEqual(config.total_jobs(), 12)
        self.assertIn("manual override", output)

    def test_missing_or_invalid_remote_cores_are_not_guessed(self):
        for cores in ("", "unavailable", "0", "-1"):
            with self.subTest(cores=cores):
                status, output, _ = self.init(remote_cores=cores)
                self.assertEqual(status, 1)
                self.assertIn("cannot detect the core count for remote Mac", output)
                self.assertFalse(self.path.exists())

    def test_missing_main_cores_are_not_guessed(self):
        status, output, probe = self.init(main_cores=None)
        self.assertEqual(status, 1)
        self.assertIn("cannot detect the main machine's core count", output)
        probe.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_zero_slot_overrides_are_rejected(self):
        for args in ({"local_jobs": 0}, {"helper": "render-node/0"}):
            with self.subTest(args=args):
                status, output, _ = self.init(**args)
                self.assertEqual(status, 1)
                self.assertIn("positive compile slot count", output)
                self.assertFalse(self.path.exists())

    def test_handwritten_config_detects_slots_with_its_ssh_transport(self):
        self.path.write_text("ROOTS=%s\nBUILD_DIR=%s\nHELPERS=render-node\n"
                             "RSH='ssh -p 2222'\n" %
                             (self.root, self.root / "build"))
        response = subprocess.CompletedProcess([], 0, "ncpu=10\n", "")
        with mock.patch.object(os, "cpu_count", return_value=6), \
                mock.patch.dict(self.globals,
                                ssh_hostname=lambda _: "198.51.100.2"), \
                mock.patch.dict(self.globals, remote=mock.Mock(
                    return_value=response)):
            config = self.namespace["Config"](str(self.path))
            self.assertEqual(config.total_jobs(), 20)
            probe = self.globals["remote"]
            self.assertEqual(probe.call_args.args[:2],
                             ("ssh -p 2222", "render-node"))

    def test_build_uses_combined_capacity_and_respects_override(self):
        (self.root / "build" / "build.ninja").touch()
        config = types.SimpleNamespace(
            build_dir=str(self.root / "build"),
            full_env=lambda: {"DISTCC_DIR": str(self.root / ".minicc")},
            total_jobs=lambda: 34)
        command = self.namespace["cmd_build"]
        for extra, expected in (([], ["-j34"]),
                                (["-j7", "target"], ["-j7", "target"])):
            with self.subTest(extra=extra):
                args = types.SimpleNamespace(build_dir=None, ninja_args=extra,
                                             no_pch=True, no_sync=True)
                with mock.patch.dict(self.globals, load_config=lambda _: config), \
                        mock.patch.object(subprocess, "run", return_value=
                                          subprocess.CompletedProcess([], 0)) as run, \
                        contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as exit_:
                        command(args)
                self.assertEqual(exit_.exception.code, 0)
                self.assertEqual(run.call_args.args[0],
                                 ["ninja", "-C", config.build_dir] + expected)
        self.assertTrue((self.root / ".minicc" / "build.lock").exists())

    @unittest.skipUnless(shutil.which("ninja"), "requires ninja")
    def test_named_build_prepares_only_its_headers_and_skips_clean_sync(self):
        build = self.root / "build"
        (build / "build.ninja").write_text(
            "rule emit\n  command = touch $out\n"
            "build my$ header.pch: emit\nbuild unused.gch: emit\n"
            "build obj: emit | my$ header.pch\nbuild bench: phony obj\n"
            "build app: emit || unused.gch\n")
        inputs = subprocess.run(["ninja", "-t", "inputs", "-E", "bench"],
                                cwd=build, capture_output=True)
        if inputs.returncode or inputs.stderr:
            self.skipTest("requires ninja -t inputs -E")
        self.init()
        cfg = self.namespace["Config"](str(self.path))
        args = types.SimpleNamespace(build_dir=None, no_pch=False, no_sync=False,
                                     ninja_args=["--", "-j2", "bench"])
        synced = []

        def sync(_):
            synced.append(sorted(p.name for p in build.glob("*.*ch")))

        with mock.patch.dict(self.globals, load_config=lambda _: cfg, do_sync=sync), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as done:
                self.namespace["cmd_build"](args)
            self.assertEqual(done.exception.code, 0)
            self.assertTrue((build / "obj").exists())
            self.namespace["cmd_build"](args)
            self.assertEqual(synced, [["my header.pch"]])
            args.ninja_args = ["bench", "app"]
            with self.assertRaises(SystemExit) as done:
                self.namespace["cmd_build"](args)
            self.assertEqual(done.exception.code, 0)
            self.assertEqual(synced[-1], ["my header.pch", "unused.gch"])

    @unittest.skipUnless(shutil.which("ccache"), "requires ccache")
    def test_doctor_checks_pch_with_build_environment(self):
        (self.root / "build" / "CMakeCache.txt").write_text(
            "CMAKE_CXX_COMPILER_LAUNCHER:STRING=ccache\n")
        (self.root / "build" / "compile_commands.json").write_text(
            '[{"command":"clang++ -include-pch header.pch -c x.cpp"}]')
        self.init(launcher="ccache")
        cfg = self.namespace["Config"](str(self.path))
        for flags, warnings in (("pch_defines", 1), ("time_macros", 0)):
            cfg.extra_env["CCACHE_SLOPPINESS"] = flags
            report = self.namespace["Report"]()
            with contextlib.redirect_stdout(io.StringIO()):
                self.namespace["check_ccache_pch"](cfg, report)
            self.assertEqual(report.warnings, warnings)

    def test_ccache_project_gets_sharing_defaults(self):
        status, output, _ = self.init(
            launcher="/opt/homebrew/bin/ccache")
        self.assertEqual(status, 0, output)
        text = self.path.read_text()
        self.assertIn("CCACHE_PREFIX=%s/bin/distcc"
                      % self.namespace["tilde"](self.namespace["DEFAULT_PREFIX"]),
                      text)
        self.assertIn("CCACHE_BASEDIR=%s" % self.root, text)
        self.assertIn("CCACHE_NOHASHDIR=1", text)
        self.assertNotIn("\nCCACHE_HASHDIR=", text)
        config = self.namespace["Config"](str(self.path))
        self.assertEqual(config.env()["CCACHE_BASEDIR"], str(self.root))
        self.assertEqual(config.env()["CCACHE_NOHASHDIR"], "1")

    def test_ccache_explicit_settings_are_not_overridden(self):
        status, output, _ = self.init(
            launcher="ccache", settings=[
                "CCACHE_BASEDIR=/somewhere/else", "CCACHE_HASHDIR=1"])
        self.assertEqual(status, 0, output)
        config = self.namespace["Config"](str(self.path))
        self.assertEqual(config.env()["CCACHE_BASEDIR"], "/somewhere/else")
        self.assertEqual(config.env()["CCACHE_HASHDIR"], "1")
        self.assertNotIn("CCACHE_NOHASHDIR", config.env())


class CcacheConfig(unittest.TestCase):
    """ccache sharing defaults derived from the build's compiler launcher."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="minicc-ccache-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "wt"
        self.build = self.project / "build"
        self.build.mkdir(parents=True)
        self.path = self.root / "project.conf"
        self.namespace = runpy.run_path(str(TOOL))

    def config(self, extra="", launcher="/opt/homebrew/bin/ccache"):
        if launcher is not None:
            (self.build / "CMakeCache.txt").write_text(
                "CMAKE_CXX_COMPILER_LAUNCHER:STRING=%s\n" % launcher)
        self.path.write_text(
            "ROOTS=%s\nBUILD_DIR=%s\nHELPERS=node=198.51.100.2/4\n"
            "LOCAL_JOBS=3\n%s" % (self.project, self.build, extra))
        return self.namespace["Config"](str(self.path))

    def clean_env(self):
        return {k: v for k, v in os.environ.items()
                if not k.startswith("CCACHE_")}

    def test_defaults_share_hits_across_directories_and_worktrees(self):
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            env = self.config().env()
        self.assertEqual(env["CCACHE_BASEDIR"], str(self.project))
        self.assertEqual(env["CCACHE_NOHASHDIR"], "1")

    def test_explicit_config_and_environment_win(self):
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            env = self.config("CCACHE_BASEDIR=/elsewhere\n"
                              "CCACHE_HASHDIR=1\n").env()
        self.assertEqual(env["CCACHE_BASEDIR"], "/elsewhere")
        self.assertEqual(env["CCACHE_HASHDIR"], "1")
        self.assertNotIn("CCACHE_NOHASHDIR", env)
        with mock.patch.dict(os.environ, dict(self.clean_env(),
                                              CCACHE_BASEDIR="/env",
                                              CCACHE_HASHDIR="1"), clear=True):
            env = self.config().env()
        self.assertNotIn("CCACHE_BASEDIR", env)
        self.assertNotIn("CCACHE_NOHASHDIR", env)

    def test_adding_hashdir_to_existing_config_disables_nohashdir(self):
        # Replacing the generated NOHASHDIR line by adding HASHDIR works,
        # and full_env does not inherit the opposite shell variable either.
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            cfg = self.config("CCACHE_NOHASHDIR=1\nCCACHE_HASHDIR=1\n")
            env = cfg.env()
            full = cfg.full_env()
        self.assertIn("CCACHE_HASHDIR", env)
        self.assertNotIn("CCACHE_NOHASHDIR", env)
        self.assertEqual(full["CCACHE_HASHDIR"], "1")
        self.assertNotIn("CCACHE_NOHASHDIR", full)
        with mock.patch.dict(os.environ, dict(self.clean_env(),
                                              CCACHE_HASHDIR="1"), clear=True):
            cfg = self.config("CCACHE_NOHASHDIR=1\n")
            full = cfg.full_env()
        self.assertEqual(full["CCACHE_NOHASHDIR"], "1")
        self.assertNotIn("CCACHE_HASHDIR", full)

    def test_env_output_unsets_conflicting_hashdir(self):
        command = self.namespace["cmd_env"]
        for shell, extra, unset, exported in (
                ({"CCACHE_NOHASHDIR": "1"}, "CCACHE_HASHDIR=1\n",
                 "CCACHE_NOHASHDIR", "CCACHE_HASHDIR"),
                ({"CCACHE_HASHDIR": "1"}, "CCACHE_NOHASHDIR=1\n",
                 "CCACHE_HASHDIR", "CCACHE_NOHASHDIR"),
                ({"CCACHE_HASHDIR": "1", "CCACHE_NOHASHDIR": "1"}, "",
                 "CCACHE_NOHASHDIR", None),
                ({"CCACHE_HASHDIR": "1", "CCACHE_NOHASHDIR": "1"},
                 "CCACHE_NOHASHDIR=1\n", "CCACHE_HASHDIR",
                 "CCACHE_NOHASHDIR")):
            with self.subTest(shell=shell, extra=extra):
                with mock.patch.dict(os.environ,
                                     dict(self.clean_env(), **shell), clear=True):
                    cfg = self.config(extra)
                    out = io.StringIO()
                    with mock.patch.dict(command.__globals__,
                                         load_config=lambda _: cfg), \
                            contextlib.redirect_stdout(out):
                        command(types.SimpleNamespace())
                text = out.getvalue()
                self.assertIn("unset %s" % unset, text)
                self.assertNotIn("unset %s" % exported, text)
                if exported:
                    self.assertIn("export %s=" % exported, text)

    def test_multiple_roots_skip_basedir_but_keep_nohashdir(self):
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            cfg = self.config()
            cfg.roots.append(str(self.root / "other"))
            env = cfg.env()
        self.assertNotIn("CCACHE_BASEDIR", env)
        self.assertEqual(env["CCACHE_NOHASHDIR"], "1")

    def test_without_ccache_launcher_no_defaults(self):
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            env = self.config(launcher=None).env()
        self.assertNotIn("CCACHE_BASEDIR", env)
        self.assertNotIn("CCACHE_NOHASHDIR", env)

    def test_sccache_is_not_ccache(self):
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            env = self.config(launcher="sccache").env()
        self.assertNotIn("CCACHE_BASEDIR", env)
        self.assertNotIn("CCACHE_NOHASHDIR", env)

    def test_cmake_semicolon_launcher_list_matches_ccache(self):
        with mock.patch.dict(os.environ, self.clean_env(), clear=True):
            env = self.config(launcher="ccache;distcc").env()
        self.assertEqual(env["CCACHE_BASEDIR"], str(self.project))
        self.assertEqual(env["CCACHE_NOHASHDIR"], "1")

    def test_symlinked_build_dir_with_other_depth_skips_basedir(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            base = Path(d).resolve()
            project = base / "a" / "b" / "c" / "wt"
            project.mkdir(parents=True)
            real = base / "phys"        # shallower than the logical path
            real.mkdir()
            (real / "CMakeCache.txt").write_text(
                "CMAKE_CXX_COMPILER_LAUNCHER:STRING=ccache\n")
            link = project / "build-link"
            link.symlink_to(real)
            self.path.write_text(
                "ROOTS=%s\nBUILD_DIR=%s\nHELPERS=node=198.51.100.2/4\n"
                "LOCAL_JOBS=3\n" % (project, link))
            with mock.patch.dict(os.environ, self.clean_env(), clear=True):
                env = self.namespace["Config"](str(self.path)).env()
        self.assertNotIn("CCACHE_BASEDIR", env)
        self.assertEqual(env["CCACHE_NOHASHDIR"], "1")


class BuildQueue(unittest.TestCase):
    """build and sync serialize on DISTCC_DIR/build.lock."""

    CHILD = r'''
import runpy
import sys
namespace = runpy.run_path(sys.argv[1])
class Config:
    def full_env(self):
        return {"DISTCC_DIR": sys.argv[2]}
print("START", flush=True)
with namespace["build_queue"](Config()):
    print("ACQUIRED", flush=True)
'''

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="minicc-queue-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = self.root / ".minicc"
        self.state.mkdir()
        self.lock = self.state / "build.lock"
        self.namespace = runpy.run_path(str(TOOL))
        self.cfg = types.SimpleNamespace(
            full_env=lambda: {"DISTCC_DIR": str(self.state)})

    def hold_lock(self, pid):
        fd = os.open(str(self.lock), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, ("%d\n" % pid).encode())
        return fd

    def test_waits_for_running_build_and_reports_its_pid(self):
        fd = self.hold_lock(4242)
        try:
            child = subprocess.Popen(
                [os.sys.executable, "-c", self.CHILD, str(TOOL),
                 str(self.state)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.addCleanup(child.wait, 5)
            self.addCleanup(child.stdout.close)
            self.assertEqual(child.stdout.readline().strip(), "START")
            waiting = child.stdout.readline()
            self.assertIn("another build is running (pid 4242)", waiting)
            ready, _, _ = select.select([child.stdout], [], [], 0.3)
            self.assertEqual(ready, [])
        finally:
            os.ftruncate(fd, 0)
            os.close(fd)
        self.assertEqual(child.stdout.readline().strip(), "ACQUIRED")
        self.assertEqual(child.wait(timeout=5), 0)
        self.assertTrue(self.lock.read_text().split()[0].isdigit())

    def test_disabled_queue_does_not_wait(self):
        fd = self.hold_lock(4242)
        try:
            entered = []
            with contextlib.redirect_stdout(io.StringIO()) as out:
                with self.namespace["build_queue"](self.cfg, enabled=False):
                    entered.append(True)
            self.assertEqual(entered, [True])
            self.assertEqual(out.getvalue(), "")
        finally:
            os.close(fd)

    def test_sync_queues_and_honors_no_lock(self):
        helper = types.SimpleNamespace(ssh="remote-mac")
        fake_distcc = self.root / "distcc"
        fake_distcc.write_text("")
        cfg = types.SimpleNamespace(
            distcc=lambda: str(fake_distcc), helpers=[helper],
            full_env=lambda: {"DISTCC_DIR": str(self.state)})
        command = self.namespace["cmd_sync"]
        done = subprocess.CompletedProcess([], 0)
        args = types.SimpleNamespace(host=[], no_lock=False)
        with mock.patch.dict(command.__globals__, load_config=lambda _: cfg), \
                mock.patch.object(subprocess, "run", return_value=done) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            command(args)
        self.assertTrue(self.lock.exists())
        self.assertEqual(run.call_args.args[0],
                         [str(fake_distcc), "--mirror-sync"])
        fd = self.hold_lock(4242)
        try:
            args.no_lock = True
            with mock.patch.dict(command.__globals__, load_config=lambda _: cfg), \
                    mock.patch.object(subprocess, "run", return_value=done), \
                    contextlib.redirect_stdout(io.StringIO()):
                command(args)
        finally:
            os.close(fd)


class MirrorBuildScript(unittest.TestCase):
    def test_combined_distcc_slots_and_manual_override(self):
        with tempfile.TemporaryDirectory(prefix="distcc-budget-") as directory:
            root = Path(directory)
            log = root / "ninja.log"
            ninja = root / "ninja"
            ninja.write_text("#!/bin/sh\ncase \"$*\" in *'-t targets all'*) "
                             "exit 0;; esac\nprintf '%s\\n' \"$*\" "
                             "> \"$NINJA_TEST_LOG\"\n")
            ninja.chmod(0o755)
            distcc = root / "distcc"
            distcc.write_text("#!/bin/sh\ncase \"$1\" in -j) echo 34;; "
                              "--mirror-sync) exit 0;; *) exit 1;; esac\n")
            distcc.chmod(0o755)
            script = TOOL.parent / "mirror-build.sh"
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                       DISTCC=str(distcc), NINJA_TEST_LOG=str(log))
            for flags, expected in (([], "-C build -j 34"),
                                    (["-j7", "target"], "-C build -j7 target")):
                result = subprocess.run(["/bin/bash", str(script), "build"] + flags,
                                        env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(log.read_text().strip(), expected)


class MiniccIdentity(unittest.TestCase):
    """The minicc rename: own state dir, pre-rename configs still found."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="minicc-identity-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.namespace = runpy.run_path(str(TOOL))
        self.globals = self.namespace["Config"].__init__.__globals__

    def config(self, extra=""):
        path = self.root / "project.conf"
        path.write_text(
            "ROOTS=%s\nBUILD_DIR=%s\nHELPERS=\"node=198.51.100.2/4\"\n"
            "LOCAL_JOBS=3\n%s" % (self.root, self.root, extra))
        return self.namespace["Config"](str(path))

    def test_state_dir_defaults_to_minicc_home(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DISTCC_DIR", None)
            cfg = self.config()
            self.assertEqual(cfg.env()["DISTCC_DIR"],
                             os.path.join(self.globals["HOME"], ".minicc"))

    def test_state_dir_respects_environment_and_config(self):
        with mock.patch.dict(os.environ, {"DISTCC_DIR": "/from/env"}):
            self.assertEqual(self.config().env()["DISTCC_DIR"], "/from/env")
            cfg = self.config("DISTCC_DIR=/from/config\n")
            self.assertEqual(cfg.env()["DISTCC_DIR"], "/from/config")

    def test_legacy_config_dir_is_read_as_fallback(self):
        new = self.root / "minicc"
        legacy = self.root / "distcc-mirror"
        new.mkdir()
        legacy.mkdir()
        (legacy / "old.conf").write_text("")
        (legacy / "both.conf").write_text("")
        (new / "both.conf").write_text("")
        with mock.patch.dict(self.globals, CONFIG_DIR=str(new),
                             LEGACY_CONFIG_DIR=str(legacy)):
            paths = self.namespace["all_config_paths"]()
            self.assertEqual([os.path.basename(p) for p in paths],
                             ["both.conf", "old.conf"])
            self.assertEqual(self.namespace["config_path_for"]("old"),
                             str(legacy / "old.conf"))
            self.assertEqual(self.namespace["config_path_for"]("both"),
                             str(new / "both.conf"))


if __name__ == "__main__":
    unittest.main()
