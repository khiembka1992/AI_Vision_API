@echo off

REM Kiểm tra nếu cổng 8888 đã được sử dụng
for /f "tokens=5" %%a in ('netstat -ano ^| find "8888" ^| find "LISTENING"') do (
    echo Port 8888 is already in use. Exiting...
    exit /b
)

REM Nếu cổng chưa được sử dụng, chạy chương trình
Python312\python.exe -m uvicorn service:app --host 127.0.0.1 --port 8888 --workers 1 --no-access-log