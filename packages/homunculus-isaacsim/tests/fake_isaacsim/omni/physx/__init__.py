class _PhysX:
    def update_transformations(self, to_fast_cache, to_usd, velocities_to_usd, velocities_in_local_space):
        pass


def get_physx_interface():
    return _PhysX()
