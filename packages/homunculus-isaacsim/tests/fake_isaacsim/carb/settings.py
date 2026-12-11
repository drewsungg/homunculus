class _Settings:
    def __init__(self):
        self.values = {}

    def set(self, path, value):
        self.values[path] = value

    def get(self, path):
        return self.values.get(path)


_settings = _Settings()


def get_settings():
    return _settings
