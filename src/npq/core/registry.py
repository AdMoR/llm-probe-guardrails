EXPERIMENTS: dict[str, type] = {}


def register(id_: str):
    def deco(cls):
        EXPERIMENTS[id_] = cls
        cls.id = id_
        return cls
    return deco
