"""
Main entry point for Future Location Prediction System
This file can be used as an alternative entry point to app.py
"""

import streamlit.web.cli as stcli
import sys

if __name__ == "__main__":
    # Run Streamlit app
    sys.argv = ["streamlit", "run", "app.py"]
    sys.exit(stcli.main())

