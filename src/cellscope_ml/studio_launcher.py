"""Launch the local Streamlit user interface."""
import subprocess
import sys
from pathlib import Path


def main():
    app = Path(__file__).with_name('studio_app.py')
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('Streamlit missing. Install: python -m pip install -e ".[app]"', file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(app),
                            '--server.address', '127.0.0.1'])


if __name__ == '__main__':
    sys.exit(main())
