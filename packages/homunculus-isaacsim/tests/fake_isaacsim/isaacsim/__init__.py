"""A fake of the parts of Isaac Sim that isaac.py uses, for tests on machines with no Isaac Sim.

The names and signatures follow Isaac Sim 5.1's source (isaacsim.core.api, .prims, .utils, .storage.native). The
behaviour is made up: joints move toward their targets at their speed limit, with no physics. A test that passes
against this shows that isaac.py calls the API it was written against in a consistent way, and nothing about
Isaac Sim itself.
"""

_state = {"started": False, "world": None, "references": []}


class SimulationApp:
    def __init__(self, launch_config=None, experience=""):
        # The real one writes to stdout too, which is why the worker's wire is a socket.
        print("Starting kit application with the following args: ", launch_config)
        _state["started"] = True

    def close(self):
        _state["started"] = False


def _require_app(module):
    """The real extensions load only once the app exists; importing them before that fails."""
    if not _state["started"]:
        raise ImportError(f"{module} was imported before SimulationApp was created")
