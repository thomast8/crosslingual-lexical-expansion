from cachetools import LRUCache
from cachetools.keys import hashkey

cache = LRUCache(maxsize=128)


def make_hashable(*args, **kwargs):
    return hashkey(*args, **kwargs)
