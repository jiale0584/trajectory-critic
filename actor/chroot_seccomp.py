"""Explicit Linux fallback for namespace-restricted hosts; never an automatic downgrade.

An immutable stdlib-only runtime is copied into a fresh chroot, the candidate is
run as nobody with no capabilities, and an additional seccomp filter denies
networking, process creation and cross-process access. No host /proc is mounted.
"""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def prepare(destination):
    destination.mkdir(parents=True, exist_ok=False)
    python = Path(sys.executable).resolve()
    prefix = Path(sys.base_prefix).resolve()
    stdlib = prefix / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}'
    shutil.copytree(stdlib, destination / stdlib.relative_to('/'),
        ignore=shutil.ignore_patterns('site-packages', '__pycache__', '*.pyc'))
    copy_file(python, destination / python.relative_to('/'))
    binaries = [python, *stdlib.glob('lib-dynload/*.so')]
    for binary in binaries:
        output = subprocess.check_output(['ldd', str(binary)], text=True)
        for line in output.splitlines():
            tokens = line.split()
            paths = [token for token in tokens if token.startswith('/')]
            for item in paths:
                source = Path(item).resolve()
                if source.is_file():
                    copy_file(source, destination / Path(item).relative_to('/'))
    # Also preserve interpreter-relative lookup for libpython.
    for source in (prefix / 'lib').glob('libpython*.so*'):
        copy_file(source.resolve(), destination / source.relative_to('/'))
    for directory in ('workspace', 'tmp', 'dev'):
        (destination / directory).mkdir(exist_ok=True)
    (destination / 'dev/null').touch()
    tree = hashlib.sha256()
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            tree.update(str(path.relative_to(destination)).encode())
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1048576), b''):
                    tree.update(chunk)
    (destination / 'runtime.json').write_text(json.dumps({'python': str(python), 'stdlib': str(stdlib),
        'backend': 'chroot-seccomp-nobody-v1', 'network': 'denied', 'fork': 'denied',
        'host_proc': 'absent', 'runtime_tree_sha256': tree.hexdigest()}))
    for path in destination.rglob('*'):
        path.chmod(0o555 if path.is_dir() or path.stat().st_mode & 0o111 else 0o444)
    destination.chmod(0o555)


def seccomp_filter():
    library = ctypes.CDLL(ctypes.util.find_library('seccomp'), use_errno=True)
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    context = library.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError('seccomp_init failed')
    denied = ('socket socketpair connect bind listen accept accept4 sendto sendmsg recvfrom recvmsg '
        'fork vfork clone clone3 unshare setns ptrace process_vm_readv process_vm_writev kcmp '
        'kill tkill tgkill pidfd_open pidfd_getfd pidfd_send_signal mount umount2 pivot_root chroot '
        'bpf userfaultfd perf_event_open io_uring_setup open_by_handle_at keyctl add_key request_key').split()
    for name in denied:
        number = library.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and library.seccomp_rule_add(context, 0x50001, number, 0) != 0:
            raise RuntimeError('seccomp rule failed: ' + name)
    return library, context


def execute(runtime, repo, arguments):
    if os.geteuid() != 0:
        raise RuntimeError('explicit chroot backend requires root to establish jail, then drops privileges')
    spec = json.loads((runtime / 'runtime.json').read_text())
    library, context = seccomp_filter()
    libc = ctypes.CDLL(None, use_errno=True)
    with tempfile.TemporaryDirectory(prefix='tc-seccomp-jail-') as temporary:
        jail = Path(temporary) / 'root'
        shutil.copytree(runtime, jail, copy_function=os.link)
        jail.chmod(0o755)
        shutil.rmtree(jail / 'workspace')
        shutil.copytree(repo, jail / 'workspace', symlinks=True)
        for path in [jail / 'workspace', *(jail / 'workspace').rglob('*')]:
            if not path.is_symlink():
                path.chmod(0o777 if path.is_dir() else 0o666)
        (jail / 'tmp').chmod(0o777)
        # Recreate these rather than changing the immutable template's hardlinks.
        (jail / 'dev/null').unlink()
        (jail / 'dev/null').touch(mode=0o666)
        (jail / 'dev/null').chmod(0o666)

        def confine():
            os.chroot(jail)
            os.chdir('/workspace')
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
            if os.geteuid() == 0 or libc.prctl(38, 1, 0, 0, 0) != 0:
                raise RuntimeError('privilege drop/no_new_privs failed')
            if library.seccomp_load(context) != 0:
                raise RuntimeError('seccomp_load failed')

        try:
            result = subprocess.run([spec['python'], '-I', '-S', '-B', *arguments], preexec_fn=confine,
                env={'PATH': '/nonexistent', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0'},
                close_fds=True)
            return result.returncode
        finally:
            library.seccomp_release(context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--repo', type=Path)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.prepare:
            prepare(args.prepare)
        else:
            arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
            raise SystemExit(execute(args.runtime, args.repo, arguments))
    except Exception as exc:
        print('tc-sandbox: ' + repr(exc), file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(125)


if __name__ == '__main__':
    main()
