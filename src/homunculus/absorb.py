"""Embodiment plugin lifecycle: `homunculus absorb` and `homunculus shed`.

Embodiment plugins are standard Python distributions that declare entry points in
`homunculus.backends` and/or `homunculus.rigs`. Official embodiments live under `packages/`
in this workspace and are downloaded into an ABI-keyed overlay environment at
`$HOMUNCULUS_HOME/plugins/py<major>.<minor>/` so core `homunculus` stays lightweight and
vendor-free across `uv tool install`, `uv run`, and `pip install`.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import shutil
import site
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .runtime import StartupError

BACKEND_ENTRY_POINTS = "homunculus.backends"
RIG_ENTRY_POINTS = "homunculus.rigs"
COMMAND_ENTRY_POINTS = "homunculus.commands"
_CATALOG_PATH = Path(__file__).parent / "catalog.toml"


@dataclass(frozen=True)
class BodyEntry:
    """One official plugin declared in `catalog.toml`."""

    name: str
    package: str
    subdirectory: str
    description: str
    repo: str | None = None
    ref: str | None = None
    aliases: tuple[str, ...] = ()
    backends: tuple[str, ...] = ()
    rigs: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()


@dataclass(frozen=True)
class Catalog:
    repo: str
    ref: str
    bodies: dict[str, BodyEntry]


@dataclass(frozen=True)
class BodyStatus:
    name: str
    package: str
    absorbed: bool
    source: str  # "catalog" | "external"
    backends: list[str]
    rigs: list[str]
    description: str
    commands: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AbsorbResult:
    name: str
    package: str
    source: str
    editable: bool
    overlay: str
    backends: list[str]
    rigs: list[str]
    commands: list[str] = field(default_factory=list)
    sim_checks: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class _Discovered:
    backends: list[str] = field(default_factory=list)
    rigs: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ShedResult:
    name: str
    package: str
    overlay: str


def home_dir(home: Path | None = None) -> Path:
    if home is not None:
        return home.expanduser().resolve()
    env = os.environ.get("HOMUNCULUS_HOME")
    return Path(env).expanduser().resolve() if env else (Path.home() / ".homunculus").resolve()


def bodies_dir(home: Path | None = None) -> Path:
    return home_dir(home) / "bodies"


def list_data_bodies(home: Path | None = None) -> dict[str, Path]:
    """Return `{name: resolved_folder}` for declarative data bodies absorbed into `$HOMUNCULUS_HOME/bodies/`."""
    root = bodies_dir(home)
    if not root.is_dir():
        return {}
    found: dict[str, Path] = {}
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        target = entry.resolve()
        if target.is_dir() and ((target / "body.toml").is_file() or (target / "rig.toml").is_file()):
            found[entry.name.lower()] = target
    return found


def overlay_dir(home: Path | None = None) -> Path:
    return home_dir(home) / "plugins" / f"py{sys.version_info.major}.{sys.version_info.minor}"


def overlay_python(overlay: Path) -> Path:
    if sys.platform == "win32":
        return overlay / "Scripts" / "python.exe"
    return overlay / "bin" / "python"


def overlay_site_packages(overlay: Path) -> Path:
    if sys.platform == "win32":
        return overlay / "Lib" / "site-packages"
    return overlay / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"


def activate_plugins(home: Path | None = None) -> Path | None:
    """Make absorbed plugins in `$HOMUNCULUS_HOME/plugins/py<X.Y>` visible to imports and entry_points()."""
    sp = overlay_site_packages(overlay_dir(home))
    if not sp.is_dir():
        return None
    sp_str = str(sp)
    if sp_str not in sys.path:
        site.addsitedir(sp_str)
        importlib.invalidate_caches()
    return sp


def load_catalog() -> Catalog:
    raw = tomllib.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    bodies: dict[str, BodyEntry] = {}
    for name, cfg in raw.get("bodies", {}).items():
        repo_val = cfg.get("repo")
        ref_val = cfg.get("ref")
        bodies[name] = BodyEntry(
            name=name,
            package=str(cfg["package"]),
            subdirectory=str(cfg.get("subdirectory", "")),
            description=str(cfg.get("description", "")),
            repo=str(repo_val) if repo_val else None,
            ref=str(ref_val) if ref_val else None,
            aliases=tuple(str(a) for a in cfg.get("aliases", ())),
            backends=tuple(str(b) for b in cfg.get("backends", ())),
            rigs=tuple(str(r) for r in cfg.get("rigs", ())),
            commands=tuple(str(c) for c in cfg.get("commands", ())),
        )
    return Catalog(repo=str(raw["repo"]), ref=str(raw.get("ref", "main")), bodies=bodies)


def _norm(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def find_catalog_entry(name: str, cat: Catalog | None = None) -> BodyEntry | None:
    cat = cat or load_catalog()
    key = _norm(name)
    for entry in cat.bodies.values():
        if _norm(entry.name) == key or _norm(entry.package) == key:
            return entry
        if any(_norm(alias) == key for alias in entry.aliases):
            return entry
    return None


def _hint(attr: str, value: str) -> str | None:
    cat = load_catalog()
    key = value.strip().lower()
    for entry in cat.bodies.values():
        if any(item.lower() == key for item in getattr(entry, attr)):
            return f"run: homunculus absorb {entry.name}"
    return None


def hint_for_backend(backend: str) -> str | None:
    return _hint("backends", backend)


def hint_for_rig(rig: str) -> str | None:
    return _hint("rigs", rig)


def hint_for_command(command: str) -> str | None:
    return _hint("commands", command)


def load_command(name: str) -> Callable[[list[str]], int]:
    """Load an installed `homunculus.commands` entry point by name, or explain how to absorb it."""
    activate_plugins()
    for ep in importlib.metadata.entry_points(group=COMMAND_ENTRY_POINTS):
        if ep.name == name:
            return ep.load()
    hint = hint_for_command(name)
    if hint:
        raise StartupError(f"command {name!r} is not installed yet — {hint}")
    raise StartupError(f"no plugin command named {name!r} is installed")


def _local_workspace_root() -> Path | None:
    """Return the local git workspace root if homunculus is running from a checkout containing `packages/`."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() and (candidate / "packages").is_dir():
        return candidate
    return None


def _is_direct_source(target: str) -> bool:
    if target.startswith(("git+", "http://", "https://", "file://", ".", "/", "~")):
        return True
    return Path(target).expanduser().exists()


def _discovered_by_dist(home: Path | None = None) -> dict[str, _Discovered]:
    """Return `{normalized_dist_name: _Discovered}` across all active environments."""
    activate_plugins(home)
    by_dist: dict[str, _Discovered] = {}
    group_attrs = (
        (BACKEND_ENTRY_POINTS, "backends"),
        (RIG_ENTRY_POINTS, "rigs"),
        (COMMAND_ENTRY_POINTS, "commands"),
    )
    for group, attr in group_attrs:
        for ep in importlib.metadata.entry_points(group=group):
            dist_name = _norm(ep.dist.name) if ep.dist is not None else "__unknown__"
            bucket: list[str] = getattr(by_dist.setdefault(dist_name, _Discovered()), attr)
            if ep.name not in bucket:
                bucket.append(ep.name)
    for item in by_dist.values():
        item.backends.sort()
        item.rigs.sort()
        item.commands.sort()
    return by_dist


def _overlay_dists(home: Path | None = None) -> dict[str, str]:
    """Return `{normalized_dist_name: original_dist_name}` installed specifically in the plugin overlay."""
    sp = overlay_site_packages(overlay_dir(home))
    if not sp.is_dir():
        return {}
    found: dict[str, str] = {}
    for dist in importlib.metadata.distributions(path=[str(sp)]):
        name = dist.metadata.get("Name")
        if name:
            found[_norm(name)] = name
    return found


def list_bodies(home: Path | None = None) -> list[BodyStatus]:
    cat = load_catalog()
    by_dist = _discovered_by_dist(home)
    overlay = _overlay_dists(home)
    seen: set[str] = set()
    statuses: list[BodyStatus] = []
    for entry in cat.bodies.values():
        key = _norm(entry.package)
        seen.add(key)
        disc = by_dist.get(key)
        installed_backends = disc.backends if disc else []
        installed_rigs = disc.rigs if disc else []
        installed_commands = disc.commands if disc else []
        absorbed = key in overlay or bool(installed_backends or installed_rigs or installed_commands)
        statuses.append(
            BodyStatus(
                name=entry.name,
                package=entry.package,
                absorbed=absorbed,
                source="catalog",
                backends=installed_backends or list(entry.backends),
                rigs=installed_rigs or list(entry.rigs),
                commands=installed_commands or list(entry.commands),
                description=entry.description,
            )
        )
    for dist_key, disc in sorted(by_dist.items()):
        if dist_key in seen or dist_key == "__unknown__":
            continue
        pkg = overlay.get(dist_key, dist_key)
        statuses.append(
            BodyStatus(
                name=pkg,
                package=pkg,
                absorbed=True,
                source="external",
                backends=disc.backends,
                rigs=disc.rigs,
                commands=disc.commands,
                description="External absorbed plugin",
            )
        )
    for body_name, folder in sorted(list_data_bodies(home).items()):
        if body_name in {s.name.lower() for s in statuses}:
            continue
        manifest = folder / "body.toml" if (folder / "body.toml").is_file() else folder / "rig.toml"
        try:
            desc = str(tomllib.loads(manifest.read_text(encoding="utf-8")).get("description", "Absorbed robot body"))
        except (OSError, tomllib.TOMLDecodeError):
            desc = "Absorbed robot body"
        statuses.append(
            BodyStatus(
                name=body_name,
                package=body_name,
                absorbed=True,
                source="body",
                backends=[],
                rigs=[body_name],
                commands=[],
                description=desc,
            )
        )
    return statuses


def _run_installer(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        tail = "\n".join(detail.splitlines()[-12:]) if detail else f"exit status {proc.returncode}"
        raise StartupError(f"plugin command failed (`{' '.join(cmd)}`):\n{tail}")


def _ensure_overlay(overlay: Path) -> Path:
    py = overlay_python(overlay)
    if py.is_file():
        return py
    overlay.parent.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if uv:
        _run_installer([uv, "venv", "--python", sys.executable, "--no-project", str(overlay)])
        return py
    _run_installer([sys.executable, "-m", "venv", str(overlay)])
    return py


def _install_into_overlay(overlay: Path, spec: str, *, editable: bool) -> None:
    py = _ensure_overlay(overlay)
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "pip", "install", "--python", str(py)]
        if editable:
            cmd.extend(["-e", spec])
        else:
            cmd.append(spec)
        _run_installer(cmd)
        return
    cmd = [str(py), "-m", "pip", "install"]
    if editable:
        cmd.extend(["-e", spec])
    else:
        cmd.append(spec)
    _run_installer(cmd)


def _uninstall_from_overlay(overlay: Path, package: str) -> None:
    py = overlay_python(overlay)
    if not py.is_file():
        raise StartupError(f"{package!r} is not installed in the plugin overlay ({overlay})")
    uv = shutil.which("uv")
    if uv:
        _run_installer([uv, "pip", "uninstall", "--python", str(py), package])
        return
    _run_installer([str(py), "-m", "pip", "uninstall", "-y", package])


def _absorb_data_body(folder: Path, *, sim: bool, home: Path | None) -> AbsorbResult:
    """Register a declarative `body.toml` / `rig.toml` robot folder into `$HOMUNCULUS_HOME/bodies/` (zero venv)."""
    from . import rigs as rigs_mod

    resolved = folder.resolve()
    rig = rigs_mod.load(resolved)
    body_name = (rig.name or resolved.name).strip().lower()
    if not body_name or "/" in body_name or any(ch.isspace() for ch in body_name):
        raise StartupError(f"invalid body name {body_name!r} in {resolved}")

    root = bodies_dir(home)
    root.mkdir(parents=True, exist_ok=True)
    link = root / body_name
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir():
        shutil.rmtree(link)
    link.symlink_to(resolved)

    sim_checks: dict[str, list[dict[str, Any]]] = {}
    if sim:
        try:
            from .backends.mujoco import check as check_rig
        except ImportError as error:
            raise StartupError(f"cannot run --sim rig check: {error}\n{rigs_mod.NEEDS_MUJOCO}") from None
        steps = check_rig(resolved, home_dir(home) / "images")
        sim_checks[body_name] = [{"name": s.name, "passed": s.passed, "detail": s.detail} for s in steps]

    return AbsorbResult(
        name=body_name,
        package=body_name,
        source=str(resolved),
        editable=True,
        overlay=str(root),
        backends=[],
        rigs=[body_name],
        commands=[],
        sim_checks=sim_checks,
    )


def _is_data_body_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and not (path / "pyproject.toml").is_file()
        and ((path / "body.toml").is_file() or (path / "rig.toml").is_file())
    )


def absorb(
    target: str,
    *,
    sim: bool = False,
    source: str | None = None,
    home: Path | None = None,
) -> AbsorbResult:
    """Absorb a declarative robot body folder (`body.toml` + URDF/MJCF) or Python embodiment plugin."""
    if source is not None:
        local = Path(source).expanduser()
        if _is_data_body_dir(local):
            return _absorb_data_body(local, sim=sim, home=home)
    elif _is_direct_source(target):
        local = Path(target).expanduser()
        if _is_data_body_dir(local):
            return _absorb_data_body(local, sim=sim, home=home)

    cat = load_catalog()
    entry = find_catalog_entry(target, cat)
    editable = False
    if source is not None:
        install_spec = source
        local = Path(source).expanduser()
        if local.is_dir() and (local / "pyproject.toml").is_file():
            install_spec = str(local.resolve())
            editable = True
    elif entry is not None:
        workspace = _local_workspace_root()
        local_pkg = (
            workspace / entry.subdirectory
            if workspace is not None and entry.repo is None and entry.subdirectory
            else None
        )
        if local_pkg is not None and (local_pkg / "pyproject.toml").is_file():
            install_spec = str(local_pkg)
            editable = True
        else:
            repo = entry.repo or cat.repo
            ref = entry.ref or cat.ref
            sub = f"#subdirectory={entry.subdirectory}" if entry.subdirectory else ""
            install_spec = f"{entry.package} @ git+{repo}@{ref}{sub}"
    elif _is_direct_source(target):
        local = Path(target).expanduser()
        if local.is_dir() and (local / "pyproject.toml").is_file():
            install_spec = str(local.resolve())
            editable = True
        else:
            install_spec = target
    else:
        known = ", ".join(sorted(cat.bodies))
        raise StartupError(
            f"unknown embodiment {target!r}; known bodies: {known}. "
            "Pass a local path (./my-arm) or git+https://... URL for an external plugin."
        )

    overlay = overlay_dir(home)
    before = set(_overlay_dists(home))
    _install_into_overlay(overlay, install_spec, editable=editable)
    importlib.invalidate_caches()
    activate_plugins(home)
    importlib.invalidate_caches()

    after_overlay = _overlay_dists(home)
    by_dist = _discovered_by_dist(home)

    if entry is not None:
        dist_key = _norm(entry.package)
        pkg_name = after_overlay.get(dist_key, entry.package)
        body_name = entry.name
        disc = by_dist.get(dist_key)
        backends = disc.backends if disc else list(entry.backends)
        rigs = disc.rigs if disc else list(entry.rigs)
        commands = disc.commands if disc else list(entry.commands)
    else:
        added = [k for k in after_overlay if k not in before and k in by_dist]
        dist_key = added[0] if added else next((k for k in after_overlay if k in by_dist), "")
        pkg_name = after_overlay.get(dist_key, target)
        body_name = pkg_name
        disc = by_dist.get(dist_key)
        backends = disc.backends if disc else []
        rigs = disc.rigs if disc else []
        commands = disc.commands if disc else []

    sim_checks: dict[str, list[dict[str, Any]]] = {}
    if sim and rigs:
        from . import rigs as rigs_mod

        try:
            from .backends.mujoco import check as check_rig
        except ImportError as error:
            raise StartupError(f"cannot run --sim rig check: {error}\n{rigs_mod.NEEDS_MUJOCO}") from None
        images = home_dir(home) / "images"
        for rig_name in rigs:
            steps = check_rig(rigs_mod.find(rig_name), images)
            sim_checks[rig_name] = [
                {"name": s.name, "passed": s.passed, "detail": s.detail} for s in steps
            ]

    return AbsorbResult(
        name=body_name,
        package=pkg_name,
        source=install_spec,
        editable=editable,
        overlay=str(overlay),
        backends=backends,
        rigs=rigs,
        commands=commands,
        sim_checks=sim_checks,
    )


def shed(target: str, *, home: Path | None = None) -> ShedResult:
    """Remove a previously absorbed declarative body or embodiment plugin."""
    body_key = target.strip().lower()
    root = bodies_dir(home)
    body_link = root / body_key
    if body_link.is_symlink() or body_link.exists():
        if body_link.is_symlink() or body_link.is_file():
            body_link.unlink()
        else:
            shutil.rmtree(body_link)
        return ShedResult(name=body_key, package=body_key, overlay=str(root))

    cat = load_catalog()
    entry = find_catalog_entry(target, cat)
    package = entry.package if entry is not None else target
    body_name = entry.name if entry is not None else target
    overlay = overlay_dir(home)
    installed = _overlay_dists(home)
    if _norm(package) not in installed:
        raise StartupError(f"embodiment {body_name!r} ({package}) is not absorbed in {overlay}")
    exact_pkg = installed[_norm(package)]
    _uninstall_from_overlay(overlay, exact_pkg)
    importlib.invalidate_caches()
    return ShedResult(name=body_name, package=exact_pkg, overlay=str(overlay))
