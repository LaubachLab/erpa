"""Stage outputs before publishing them, so a failure never leaves half a result.

``output_directory`` and ``write_files`` stage whole folders. ``install_files``
replaces a set of finished files and rolls back on failure.
"""
from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import tempfile


def _exists_message(path):
    return (f"Output folder already exists: {path}. Delete the older folder if it is "
            "no longer needed, or choose a new output folder name.")


@contextmanager
def output_directory(path, *, overwrite=False):
    """Write into a staging folder and publish only after successful completion.

    By default an existing destination, even an empty folder, raises. With an
    explicit overwrite=True, preserve unrelated files and keep the previous
    folder as a backup until the replacement succeeds. An installation failure
    restores the previous folder. Use a separate destination for every run.
    """
    output = Path(path).expanduser().absolute()
    if output.is_symlink():
        raise ValueError("Output folders cannot be symbolic links.")
    if output.exists() and not overwrite:
        raise FileExistsError(_exists_message(output))
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}-staging-"))
    staging, backup = temp / "new", temp / "previous"
    keep_backup = False
    try:
        if output.exists():
            shutil.copytree(output, staging, symlinks=True)
        else:
            staging.mkdir()
        yield staging
        if output.exists():
            if not overwrite:
                raise FileExistsError(_exists_message(output))
            os.replace(output, backup)
        try:
            os.replace(staging, output)
        except BaseException:
            if backup.exists():
                try:
                    os.replace(backup, output)
                except OSError as exc:
                    keep_backup = True
                    raise RuntimeError(f"Could not restore the output folder; the previous files are preserved at {backup}") from exc
            raise
    finally:
        if not keep_backup:
            shutil.rmtree(temp)


def write_files(output_dir, writers, *, overwrite=False, protected=()):
    """Write a coherent set of companions; reject paths that could replace inputs."""
    output = Path(output_dir).expanduser().absolute()
    for name in writers:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Output names must be filenames without directory components.")
    for source in protected:
        path = Path(source).expanduser().resolve()
        if output.resolve() == path or output.resolve() in path.parents:
            raise ValueError(f"Output would overwrite an input: {path}")
    with output_directory(output, overwrite=overwrite) as staging:
        for name, writer in writers.items():
            target = staging / name
            # A preserved unrelated link must never redirect a writer to an input.
            if target.is_symlink():
                target.unlink()
            writer(target)
    return {name: output / name for name in writers}


def install_files(staged, outputs, temp):
    """Move each staged file onto its output path; restore every output on failure.

    ``temp`` is a scratch directory on the same file system, used for backups of
    outputs that already exist.
    """
    backups, installed = {}, []
    for i, dst in enumerate(outputs):
        if dst.exists():
            backups[dst] = temp / f"backup_{i}"
            shutil.copy2(dst, backups[dst])
    try:
        for src, dst in zip(staged, outputs):
            src.replace(dst)
            installed.append(dst)
    except Exception:
        for dst in installed:
            if dst in backups:
                shutil.copy2(backups[dst], dst)
            else:
                dst.unlink()
        raise
