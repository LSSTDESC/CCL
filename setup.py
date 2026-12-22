import os
import shlex
import shutil
import sys
from subprocess import call

from setuptools import Distribution as _distribution
from setuptools import setup
from setuptools.command.build_py import build_py as _build


def _cache_matches(build_dir, expected_source, expected_python):
    cache_path = os.path.join(build_dir, "CMakeCache.txt")
    if not os.path.exists(cache_path):
        return True
    found = {}
    with open(cache_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("#", "//")) or "=" not in line:
                continue
            key_type, value = line.rstrip("\n").split("=", 1)
            key = key_type.split(":", 1)[0]
            if key in ("CMAKE_HOME_DIRECTORY", "Python3_EXECUTABLE"):
                found[key] = value
    if (
        "CMAKE_HOME_DIRECTORY" not in found
        or "Python3_EXECUTABLE" not in found
    ):
        return False
    return (
        os.path.realpath(found["CMAKE_HOME_DIRECTORY"])
        == os.path.realpath(expected_source)
        and os.path.abspath(found["Python3_EXECUTABLE"])
        == os.path.abspath(expected_python)
    )


def _compile_ccl(
    build_dir,
    download_deps,
    build_testing,
    target=None,
    forward_cmake_args=False,
    export_compile_commands=False,
):
    if not _cache_matches(build_dir, ".", sys.executable):
        shutil.rmtree(build_dir)
    os.makedirs(build_dir, exist_ok=True)
    cmd = [
        "cmake", "-S", ".", "-B", build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCCL_BUILD_PYTHON=ON",
        f"-DCCL_DOWNLOAD_DEPS={'ON' if download_deps else 'OFF'}",
        f"-DBUILD_TESTING={'ON' if build_testing else 'OFF'}",
        f"-DPython3_EXECUTABLE={sys.executable}",
    ]
    if export_compile_commands:
        cmd.append("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
    if forward_cmake_args:
        cmake_args = os.environ.get("CMAKE_ARGS", "")
        if cmake_args:
            cmd.extend(shlex.split(cmake_args))
    if call(cmd) != 0:
        raise RuntimeError(
            "Could not run CMake configuration. Make sure "
            "CMake is installed !"
        )

    build_cmd = ["cmake", "--build", build_dir, "--parallel"]
    if target is not None:
        build_cmd += ["--target", target]
    if call(build_cmd) != 0:
        raise RuntimeError("Could not build CCL")


def _link_editable_outputs(build_dir):
    for name in ("_ccllib.so", "ccllib.py"):
        src = os.path.join(build_dir, "pyccl", name)
        if not os.path.exists(src):
            raise RuntimeError(
                f"Could not find {name} in {build_dir}/pyccl; "
                "compilation or SWIG must have failed."
            )
        dst = os.path.join("pyccl", name)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(os.path.relpath(src, "pyccl"), dst)


def _copy_package_outputs(build_dir, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    for name in ("_ccllib.so", "ccllib.py"):
        src = os.path.join(build_dir, "pyccl", name)
        if not os.path.exists(src):
            raise RuntimeError(
                f"Could not find {name} in {build_dir}/pyccl; "
                "compilation or SWIG must have failed."
            )
        dst = os.path.join(dest_dir, name)
        if os.path.lexists(dst):
            os.unlink(dst)
        shutil.copy2(src, dst)


class Distribution(_distribution):
    def has_ext_modules(self):
        return True


class Build(_build):
    """Specialized Python source builder."""

    def initialize_options(self):
        super().initialize_options()
        self.build_temp = None

    def finalize_options(self):
        super().finalize_options()
        self.set_undefined_options(
            "build",
            ("build_temp", "build_temp"),
        )

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if not getattr(self, "editable_mode", False) and package == "pyccl":
            modules = [
                (pkg, mod, path)
                for pkg, mod, path in modules
                if mod != "ccllib"
            ]
        return modules

    def find_data_files(self, package, src_dir):
        files = super().find_data_files(package, src_dir)
        if not getattr(self, "editable_mode", False) and package == "pyccl":
            files = [f for f in files if f != "_ccllib.so"]
        return files

    def run(self):
        if getattr(self, "editable_mode", False):
            build_dir = os.path.join("build", "release")
            _compile_ccl(
                build_dir=build_dir,
                download_deps=False,
                build_testing=True,
                target=None,
                export_compile_commands=True,
            )
            _link_editable_outputs(build_dir)
            _build.run(self)
        else:
            _build.run(self)
            _compile_ccl(
                build_dir=self.build_temp,
                download_deps=True,
                build_testing=False,
                target="ccllib",
                forward_cmake_args=True,
            )
            dest_dir = os.path.join(self.build_lib, "pyccl")
            _copy_package_outputs(self.build_temp, dest_dir)
            self.byte_compile([os.path.join(dest_dir, "ccllib.py")])


setup(
    distclass=Distribution,
    cmdclass={'build_py': Build},
)
