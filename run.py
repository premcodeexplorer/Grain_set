# Pre-import torch before Streamlit's exec() to avoid Windows DLL reload bug
import torch  # noqa: F401 — must load before streamlit exec's the target script

from streamlit.web import cli as stcli
import sys

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", "demo.py", "--server.headless", "true"]
    stcli.main()
