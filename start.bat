@echo off
rem Starts DECA: the chatbot (Streamlit, port 8501) and the landing page (Vite, port 5173), each in its own window,
rem then opens the landing page in the browser. Close a window (or press Ctrl+C in it) to stop that part.
cd /d "%~dp0"
start "DECA chat (Streamlit)" cmd /k venv\Scripts\streamlit run src\app\app.py --server.headless true
start "DECA landing page" cmd /k "cd landing && npm run dev"
timeout /t 6 /nobreak >nul
start "" http://localhost:5173
