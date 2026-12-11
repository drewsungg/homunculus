from isaacsim import _require_app, _state

_require_app(__name__)


def add_reference_to_stage(usd_path, prim_path, prim_type="Xform"):
    if not usd_path.startswith("omniverse://fake/Isaac/") or not usd_path.endswith(".usd"):
        raise FileNotFoundError(f"the fake asset server has no {usd_path}")
    _state["references"].append((usd_path, prim_path))


class _Attribute:
    def __init__(self, values, name):
        self._values, self._name = values, name

    def __bool__(self):
        return self._name in self._values

    def Get(self):
        return self._values.get(self._name)

    def Set(self, value):
        self._values[self._name] = value


class _Vec3(tuple):
    """Like pxr.Gf.Vec3f: made from three numbers, read as a tuple."""

    def __new__(cls, *parts):
        return super().__new__(cls, parts)


class _Prim:
    def __init__(self, path, values):
        self._path, self._values = path, values

    def GetPath(self):
        return self._path

    def GetAttribute(self, name):
        return _Attribute(self._values, name)


def get_current_stage():
    """A stage with one link under each referenced prim, carrying an authored inertia."""

    class Stage:
        def Traverse(self):
            inertia = {"physics:diagonalInertia": _Vec3(1e-6, 2e-6, 3e-6)}
            links = [_Prim(f"{prim_path}/link", dict(inertia)) for _, prim_path in _state["references"]]
            return _state.setdefault("prims", links)

    return Stage()
