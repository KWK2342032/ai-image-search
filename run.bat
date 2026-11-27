@echo off
rem Run from the folder this file is in, wherever the project is placed
cd /d "%~dp0"
streamlit run app.py
