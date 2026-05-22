@echo off
REM ==============================================================================
REM Build Script for paper_openai_final
REM Compiles LaTeX with bibliography and generates PDF
REM ==============================================================================

setlocal enabledelayedexpansion

echo.
echo [INFO] Starting LaTeX compilation...
echo [INFO] Output directory: build/
echo.

REM Create build directory if it doesn't exist
if not exist build mkdir build

REM Clean old files
echo [INFO] Cleaning old build artifacts...
del build\*.aux 2>nul
del build\*.blg 2>nul
del build\*.fls 2>nul
del build\*.fdb_latexmk 2>nul

REM First pass
echo [INFO] Running pdflatex (1st pass)...
pdflatex -interaction=nonstopmode -output-directory=build main.tex > build\latex_pass1.log 2>&1
if errorlevel 1 (
    echo [ERROR] First LaTeX pass failed!
    type build\latex_pass1.log | findstr /i "error"
    exit /b 1
)

REM Bibliography
echo [INFO] Running bibtex...
cd build
bibtex main.aux > bibtex.log 2>&1
cd ..
if errorlevel 1 (
    echo [ERROR] BibTeX compilation failed!
    type build\bibtex.log
    exit /b 1
)

REM Second pass
echo [INFO] Running pdflatex (2nd pass)...
pdflatex -interaction=nonstopmode -output-directory=build main.tex > build\latex_pass2.log 2>&1
if errorlevel 1 (
    echo [WARNING] Second pass had issues, checking...
)

REM Third pass (for final references)
echo [INFO] Running pdflatex (3rd pass)...
pdflatex -interaction=nonstopmode -output-directory=build main.tex > build\latex_pass3.log 2>&1
if errorlevel 1 (
    echo [WARNING] Third pass had issues
)

REM Check for errors
echo.
echo [INFO] Checking for compilation errors...
type build\main.log | findstr /i "error" > nul
if not errorlevel 1 (
    echo [WARNING] Some errors found. Check build\main.log
) else (
    echo [SUCCESS] No fatal errors detected
)

REM Check for undefined references
type build\main.log | findstr /i "undefined\|warning" > nul
if not errorlevel 1 (
    echo [INFO] Some warnings found (check build\main.log)
)

REM Final status
if exist build\main.pdf (
    echo.
    echo ==========================================
    echo [SUCCESS] PDF generated: build\main.pdf
    echo ==========================================
    echo.
    
    REM Show file size
    for /F "usebackq" %%A in (`powershell -Command "(Get-Item build\main.pdf).length / 1MB"`) do (
        echo [INFO] PDF size: %%A MB
    )
) else (
    echo [ERROR] PDF not generated! Check logs above.
    exit /b 1
)

echo.
echo [INFO] Compilation complete.
echo [INFO] Logs available in:
echo    - build\latex_pass1.log
echo    - build\latex_pass2.log
echo    - build\latex_pass3.log
echo    - build\bibtex.log
echo.

endlocal
