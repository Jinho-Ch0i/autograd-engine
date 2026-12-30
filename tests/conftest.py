import os
import sys

# Let tests import engine.py, nn.py, tensor.py from the project folder.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
