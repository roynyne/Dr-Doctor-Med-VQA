import os
import tempfile

TEMP_DIR = tempfile.mkdtemp(prefix="fastpai-")
print(f"Temporary directory created at: {TEMP_DIR}")
