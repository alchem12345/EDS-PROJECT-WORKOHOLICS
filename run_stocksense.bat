@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python validate_m5_data.py
if errorlevel 1 goto error
python build_stocksense_m5.py --stores CA_1 TX_1
if errorlevel 1 goto error
streamlit run app.py
goto end
:error
echo.
echo StockSense stopped because a command failed. Read the error above.
pause
:end
endlocal
