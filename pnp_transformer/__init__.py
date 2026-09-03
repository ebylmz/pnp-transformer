__version__ = "0.0.1"

# Import modules with error handling for missing dependencies
try:
    from . import data
except ImportError as e:
    print(f"Warning: Could not import data module: {e}")
    dataset = None

try:
    from . import loss
except ImportError as e:
    print(f"Warning: Could not import loss module: {e}")
    losses = None

try:
    from . import models
except ImportError as e:
    print(f"Warning: Could not import models module: {e}")
    models = None

try:
    from . import utils
except ImportError as e:
    print(f"Warning: Could not import utils module: {e}")
    utils = None