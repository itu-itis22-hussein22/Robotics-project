"""Put the project root on sys.path so `import conformal`, `import data`, ... work in tests."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
