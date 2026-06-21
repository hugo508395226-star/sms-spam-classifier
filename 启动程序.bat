@echo off
chcp 65001 >nul
title 短信智检

cd /d "%~dp0"

echo ================================================
echo   短信智检 - SMS Spam Classifier
echo ================================================
echo.
echo 正在检查 Python 环境...

where python  >nul 2>nul && set PY=python  && goto :run
where python3 >nul 2>nul && set PY=python3 && goto :run
where py      >nul 2>nul && set PY=py      && goto :run

echo [错误] 未找到 Python，请先安装 Python 并添加到 PATH
echo 下载地址: https://www.python.org/downloads/
pause
exit /b 1

:run
echo.
echo Python 路径: %PY%
echo 正在启动服务... 浏览器访问 http://127.0.0.1:5000
echo 按 Ctrl+C 可停止服务
echo ================================================
echo.

%PY% run.py
pause
