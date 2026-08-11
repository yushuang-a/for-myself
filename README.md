# 智能个人介绍聊天 Agent

基于你的素材（简历/图片/自我介绍/链接）构建的 AI 数字分身：访客打开网页，先了解访客需求，再针对性介绍你；不知道时引导联系你本人。

## 快速开始

1. 安装 Python 3.11+，然后：
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

2. 配置密钥：复制 `.env.example` 为 `.env`，填入：
   - `DEEPSEEK_API_KEY`：在 https://platform.deepseek.com 申请
   - `ZHIPU_API_KEY`：在 https://open.bigmodel.cn 申请（GLM-4V-Flash 图片描述，免费）

3. 填写 `config.json` 的 `persona`（姓名、一句话介绍）和 `contact`（微信/邮箱/电话）、`links`（公开主页）。

4. 把素材放入 `materials/` 文件夹（支持 .pdf / .docx / .txt / .md / 图片）。

5. 生成知识库：
   ```bash
   ingest.bat        # 或 python -m app.ingest
   ```

6. 启动：
   ```bash
   run.bat           # 或 uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   浏览器打开 http://127.0.0.1:8000

## 更新素材

改完 `materials/` 后重新执行 `ingest.bat`，重启服务即可。

## 常见问题

- **图片没被描述**：确认 `.env` 里 `ZHIPU_API_KEY` 已填。
- **回复"暂时无法回答"**：检查 `DEEPSEEK_API_KEY` 是否有效、余额是否充足。

## 已简化的设计点（MVP 范围）

1. 回复为一次性返回，非流式；
2. 素材通过 `materials/` 文件夹管理，无 `/api/materials` 上传接口；
3. 访客意图判断融合在开场语与检索提示中，无独立后端步骤。
