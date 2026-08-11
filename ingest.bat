@echo off
chcp 65001 >nul
echo 正在生成知识库（解析 materials/ 里的素材）...
python -m app.ingest
if errorlevel 1 (
    echo.
    echo 生成失败。请检查：
    echo   - .env 里的 API key 是否填写
    echo   - materials/ 里是否有支持的素材文件
    pause
)
echo.
pause
