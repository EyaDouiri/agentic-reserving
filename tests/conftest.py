import os

# Tests use the in-memory result store only, so they never depend on (or
# pollute) the on-disk cache under .cache/results.
os.environ.setdefault("RESERVING_DISABLE_DISK_CACHE", "1")
