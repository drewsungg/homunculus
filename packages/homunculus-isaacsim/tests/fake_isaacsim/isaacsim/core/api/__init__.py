from isaacsim import _require_app, _state

_require_app(__name__)


class Scene:
    def __init__(self):
        self.objects = []
        self.ground = False

    def add(self, obj):
        self.objects.append(obj)
        return obj

    def add_default_ground_plane(self, *args, **kwargs):
        self.ground = True


class World:
    def __init__(self, physics_dt=None, rendering_dt=None, stage_units_in_meters=None, **kwargs):
        self.physics_dt = 1.0 / 60.0 if physics_dt is None else physics_dt
        self.scene = Scene()
        _state["world"] = self

    def reset(self, soft=False):
        for obj in self.scene.objects:
            obj._reset()

    def step(self, render=True, step_sim=True, update_fabric=False):
        for obj in self.scene.objects:
            obj._step(self.physics_dt)
