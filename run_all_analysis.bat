@echo off
echo ========================================
echo Statistical Business Analysis Suite
echo ========================================
echo.

echo Creating output directory...
if not exist "output" mkdir output
if not exist "output\figures" mkdir output\figures
if not exist "output\reports" mkdir output\reports
if not exist "output\data" mkdir output\data

echo.
echo [1/4] Running main analysis...
python analysis.py

echo.
echo [2/4] Running advanced statistical analysis...
python advanced_analysis.py

echo.
echo [3/4] Generating visualization dashboard...
python visualization_dashboard.py

echo.
echo [4/4] Generating report...
python report_generator.py

echo.
echo ========================================
echo Analysis Complete!
echo Check the 'output' folder for results
echo ========================================
pause