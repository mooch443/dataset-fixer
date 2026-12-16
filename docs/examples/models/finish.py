# Complete any pending writes before copying the bundle.
session.finish()
print(result.bundle.path)
