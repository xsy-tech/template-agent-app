# demos

Reference apps built with Streamlit. Each folder is a self-contained app with
its own `requirements.txt`. All data is synthetic.

| App | Use case | Live demo |
| --- | --- | --- |
| [`bi-dashboard`](bi-dashboard) | Dashboards: Nimbus BI, a revenue dashboard with layout-first loading, filters in the URL, certified metrics, drill-down drawers, and an Ask AI drawer that answers from the same data | [advanced-dashboard-demo.streamlit.app](https://advanced-dashboard-demo.streamlit.app/) |
| [`forecasting-app`](forecasting-app) | Forecasting apps: Cairn Demand lab, a Monte Carlo demand and pricing simulator with what-if levers | [forecasting-app-demo.streamlit.app](https://forecasting-app-demo.streamlit.app/) |
| [`workflow-app`](workflow-app) | Workflow apps: Cairn Reorder desk, a review queue where planners approve the purchase orders an AI agent proposes | [workflow-app-demo.streamlit.app](https://workflow-app-demo.streamlit.app/) |
| [`agent-app`](agent-app) | AI chat and agent apps: Cairn Analyst, a chat-based analyst that shows its steps, streams its answers, opens its analysis in a canvas, and drafts orders people approve | [agent-app-demo.streamlit.app](https://agent-app-demo.streamlit.app/) |

The apps run on Streamlit Community Cloud, so one that has been idle may take a
moment to wake up.

## 本地开发

本地开发和容器中的服务统一监听 `0.0.0.0`，禁止将 `127.0.0.1` 用作监听地址。浏览器使用 `localhost`、宿主机 IP 或部署域名访问。

在仓库根目录使用 Python 3.12 创建并启用虚拟环境，然后运行以下命令。

```bash
python -m pip install -r requirements.txt
(cd config/development && python -m streamlit run ../../streamlit_app.py)
```

在本机打开 <http://localhost:8501>。开发配置保存代码时自动重跑，并在页面显示完整错误。如需使用工作空间分配的端口，在启动命令末尾加上 `--server.port` 和分配的端口号。

## 生产部署

从仓库根目录构建镜像并启动容器。以下命令将服务发布到宿主机的所有 IPv4 接口。

```bash
docker build -t agent-app:local .
docker run -d --name agent-app --restart unless-stopped -p 0.0.0.0:8501:8501 agent-app:local
curl --fail http://127.0.0.1:8501/_stcore/health
docker inspect --format '{{.State.Health.Status}}' agent-app
```

容器以非 root 用户启动，默认读取 `config/production/.streamlit/config.toml`，关闭自动重跑、文件监听和浏览器错误详情。`/_stcore/health` 返回 `ok`，Docker 状态变为 `healthy` 后，即可打开 <http://127.0.0.1:8501>。正式发布使用可追溯到源码版本的镜像标签或摘要。部署网关需转发 WebSocket，应用在容器内默认使用 `8501` 端口和根路径，调整内部端口或路径时同步调整健康检查。

两套环境通过各自的工作目录加载运行配置，应用入口旁的 `.streamlit/config.toml` 提供共用主题。敏感值由部署平台在运行时通过环境变量或只读挂载提供，例如将 Streamlit 密钥文件挂载到 `/app/config/production/.streamlit/secrets.toml`。模板使用合成数据，运行只需要应用容器。仓库约定见 [AGENTS.md](AGENTS.md)。
