@echo off
chcp 65001 >nul
echo ============================================
echo  个人介绍聊天 Agent - 启动中...
echo  启动后浏览器打开: http://127.0.0.1:8000
echo  关闭本窗口即停止服务
echo ============================================
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo.
    echo 启动失败。常见原因：
    echo   - 8000 端口被占用：先关闭其他占用程序，或用下面命令杀掉占用进程
    echo       netstat -ano ^| findstr :8000
    echo       taskkill /PID 进程号 /F
    echo   - 依赖未安装：先运行  pip install -r requirements.txt
    pause
)
