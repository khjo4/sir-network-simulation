@echo off
title SIR Network Simulation
cd /d "D:\Github\sir-network-simulation"
echo Starting SIR Epidemic Simulator...
start "" cmd /c "timeout /t 4 /nobreak >nul & start http://localhost:8501"
"D:\Github\sir-network-simulation\.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true
pause
