"""Production FastAPI Gateway: SSE, WebSockets, Sessions, Facts, RAG, MCP, Health & Metrics."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from chatbot.app_container import AppContainer, create_container
from chatbot.config import Settings
from chatbot.core.security import AuthContext, AuthError, authenticate_headers
from chatbot.integrations.slack import router as slack_router
from chatbot.integrations.sse import SSE_HEADERS, stream_agent_sse
from chatbot.integrations.webhooks import router as webhook_router
from chatbot.integrations.whatsapp import router as whatsapp_router
from chatbot.pipelines.ingest import ingest_directory
from chatbot.utils.logging import tenant_id_var, trace_id_var, user_id_var
from chatbot.utils.metrics import render_prometheus_metrics

WEB_UI_PATH = Path(__file__).resolve().parent.parent / "ui" / "web" / "index.html"


class ChatRequest(BaseModel):
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    message: str = Field(min_length=1, max_length=32_000)
    model: str | None = None
    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    use_rag: bool = True


class CustomProviderRequest(BaseModel):
    name: str = Field(default="llamacpp", min_length=1, max_length=64)
    provider_type: str = Field(default="openai_compat", min_length=1, max_length=32)
    base_url: str = Field(default="", max_length=512)
    model: str = Field(default="default", min_length=1, max_length=256)
    api_key: str = ""


class FactCreateRequest(BaseModel):
    key: str = Field(min_length=1, max_length=256)
    value: str = Field(min_length=1, max_length=4096)


def _get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_auth_context(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> AuthContext:
    container = _get_container(request)
    try:
        ctx = authenticate_headers(
            authorization=authorization,
            api_key=x_api_key,
            settings=container.settings,
            requested_tenant=x_tenant_id,
            requested_user=x_user_id,
        )
        tenant_id_var.set(ctx.tenant_id)
        user_id_var.set(ctx.user_id)
        return ctx
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


AuthDep = Annotated[AuthContext, Depends(get_auth_context)]


def create_app(
    settings: Settings | None = None,
    prebuilt_container: AppContainer | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if prebuilt_container is not None:
            app.state.container = prebuilt_container
        elif not hasattr(app.state, "container"):
            app.state.container = await create_container(settings=settings)
        try:
            yield
        finally:
            if prebuilt_container is None and hasattr(app.state, "container"):
                await app.state.container.close()

    app = FastAPI(
        title="GenAI Chatbot Production API",
        version="0.2.0",
        lifespan=lifespan,
    )
    if prebuilt_container is not None:
        app.state.container = prebuilt_container

    cors_origins = settings.integrations.api.cors_origins if settings else ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next: Any) -> Response:
        tid = request.headers.get("X-Trace-Id") or uuid.uuid4().hex[:12]
        trace_id_var.set(tid)
        response: Response = await call_next(request)
        response.headers["X-Trace-Id"] = tid
        return response

    app.include_router(slack_router)
    app.include_router(whatsapp_router)
    app.include_router(webhook_router)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def web_ui() -> HTMLResponse:
        if WEB_UI_PATH.exists():
            return HTMLResponse(WEB_UI_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>GenAI Chatbot API Ready</h1>")

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    async def health_ready(request: Request, response: Response) -> dict[str, Any]:
        container = _get_container(request)
        res = await container.lifecycle.check_readiness()
        if not res.healthy:
            response.status_code = 503
        return {"status": "ready" if res.healthy else "degraded", "checks": res.checks}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=render_prometheus_metrics(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/stream")
    async def chat_stream(
        body: ChatRequest,
        request: Request,
        auth: AuthDep,
    ) -> StreamingResponse:
        container = _get_container(request)
        events = container.agent.run_stream(
            auth=auth,
            session_id=body.session_id,
            user_prompt=body.message,
            model=body.model,
            provider=body.provider,
            base_url=body.base_url,
            api_key=body.api_key,
            use_rag=body.use_rag,
            trace_id=trace_id_var.get(),
        )
        hb = container.settings.integrations.api.sse_heartbeat_sec
        return StreamingResponse(
            stream_agent_sse(events, heartbeat_sec=hb),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.post("/v1/chat")
    async def chat_sync(
        body: ChatRequest,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, Any]:
        container = _get_container(request)
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tools_used: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}

        async for ev in container.agent.run_stream(
            auth=auth,
            session_id=body.session_id,
            user_prompt=body.message,
            model=body.model,
            provider=body.provider,
            base_url=body.base_url,
            api_key=body.api_key,
            use_rag=body.use_rag,
            trace_id=trace_id_var.get(),
        ):
            if ev.type == "text_delta":
                text_parts.append(ev.content)
            elif ev.type == "thinking_delta":
                thinking_parts.append(ev.content)
            elif ev.type == "tool_result":
                tools_used.append(
                    {"tool": ev.tool_name, "args": ev.tool_args, "is_error": ev.is_error}
                )
            elif ev.type == "error":
                raise HTTPException(status_code=400, detail=ev.content)
            elif ev.type == "done":
                meta = ev.meta

        return {
            "session_id": body.session_id,
            "reply": "".join(text_parts),
            "thinking": "".join(thinking_parts),
            "tools_used": tools_used,
            "meta": meta,
        }

    @app.websocket("/v1/ws/{session_id}")
    async def chat_websocket(websocket: WebSocket, session_id: str) -> None:
        container: AppContainer = websocket.app.state.container
        try:
            auth = authenticate_headers(
                authorization=websocket.headers.get("authorization"),
                api_key=websocket.headers.get("x-api-key") or websocket.query_params.get("api_key"),
                settings=container.settings,
            )
        except AuthError as exc:
            await websocket.close(code=4401, reason=str(exc))
            return

        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_json()
                msg = str(data.get("message", "")).strip()
                if not msg:
                    continue
                async for ev in container.agent.run_stream(
                    auth=auth,
                    session_id=session_id,
                    user_prompt=msg,
                    model=data.get("model"),
                    provider=data.get("provider"),
                    base_url=data.get("base_url"),
                    api_key=data.get("api_key"),
                    use_rag=bool(data.get("use_rag", True)),
                ):
                    await websocket.send_json(
                        {
                            "type": ev.type,
                            "content": ev.content,
                            "tool_name": ev.tool_name,
                            "tool_args": ev.tool_args,
                            "is_error": ev.is_error,
                            "meta": ev.meta,
                        }
                    )
        except WebSocketDisconnect:
            return

    @app.get("/v1/sessions")
    async def list_sessions(
        request: Request, auth: AuthDep
    ) -> dict[str, Any]:
        container = _get_container(request)
        rows = await container.repos.memory.list_sessions(auth.tenant_id, user_id=auth.user_id)
        return {
            "sessions": [
                {
                    "id": s.id,
                    "title": s.title,
                    "message_count": s.message_count,
                    "updated_at": s.updated_at.isoformat() if s.updated_at else None,
                }
                for s in rows
            ]
        }

    @app.get("/v1/sessions/{session_id}/messages")
    async def get_session_messages(
        session_id: str,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, Any]:
        container = _get_container(request)
        msgs = await container.repos.memory.get_messages(auth.tenant_id, session_id, limit=200)
        return {
            "session_id": session_id,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "tool_name": m.tool_name,
                    "tool_calls": m.tool_calls,
                }
                for m in msgs
            ],
        }

    @app.delete("/v1/sessions/{session_id}")
    async def delete_session(
        session_id: str,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, bool]:
        container = _get_container(request)
        deleted = await container.repos.memory.delete_session(auth.tenant_id, session_id)
        return {"deleted": deleted}

    @app.get("/v1/facts")
    async def list_facts(
        request: Request, auth: AuthDep
    ) -> dict[str, Any]:
        container = _get_container(request)
        return {"facts": await container.memory.get_facts(auth.tenant_id, auth.user_id)}

    @app.post("/v1/facts")
    async def upsert_fact(
        body: FactCreateRequest,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, str]:
        container = _get_container(request)
        await container.memory.set_fact(auth.tenant_id, auth.user_id, body.key, body.value)
        return {"status": "saved", "key": body.key}

    @app.delete("/v1/facts/{key}")
    async def delete_fact(
        key: str,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, bool]:
        container = _get_container(request)
        return {"deleted": await container.memory.delete_fact(auth.tenant_id, auth.user_id, key)}

    @app.get("/v1/tools")
    async def list_tools(
        request: Request, auth: AuthDep
    ) -> dict[str, Any]:
        container = _get_container(request)
        schemas = container.tools.get_allowed_schemas(container.guardrails)
        return {
            "tools": [
                {
                    "name": s["function"]["name"],
                    "description": s["function"].get("description", ""),
                    "source": "mcp" if s["function"]["name"].startswith("mcp__") else "native",
                }
                for s in schemas
            ]
        }

    @app.get("/v1/mcp/servers")
    async def list_mcp_servers(
        request: Request, auth: AuthDep
    ) -> dict[str, Any]:
        container = _get_container(request)
        return {"servers": container.mcp.status_summary()}

    @app.get("/v1/providers")
    async def list_providers(
        request: Request, auth: AuthDep
    ) -> dict[str, Any]:
        container = _get_container(request)
        return {
            "default": container.settings.llm.default_provider,
            "providers": container.providers.list_providers_info(),
        }

    @app.post("/v1/providers/custom")
    async def register_custom_provider(
        body: CustomProviderRequest,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, Any]:
        container = _get_container(request)
        try:
            prov = await container.providers.register_custom_provider_async(
                name=body.name,
                base_url=body.base_url,
                model=body.model,
                api_key=body.api_key,
                provider_type=body.provider_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        reachable = True
        conn_error: str | None = None
        if hasattr(prov, "test_connection"):
            reachable, discovered, conn_error = await prov.test_connection()
        else:
            discovered = await prov.list_models()
            if body.provider_type == "ollama" and not discovered:
                reachable = False
                conn_error = "No models returned from Ollama endpoint."
                discovered = [body.model]

        meta = container.providers.custom_endpoints[prov.name]
        return {
            "status": "registered",
            "provider": prov.name,
            "provider_type": meta.get("provider_type", body.provider_type),
            "base_url": meta["base_url"],
            "reachable": reachable,
            "error": conn_error,
            "models": discovered,
        }

    @app.delete("/v1/providers/custom/{name}")
    async def remove_custom_provider(
        name: str,
        request: Request,
        auth: AuthDep,
    ) -> dict[str, bool]:
        container = _get_container(request)
        return {"deleted": await container.providers.remove_custom_provider(name)}

    @app.get("/v1/models")
    async def list_models(
        request: Request, auth: AuthDep
    ) -> dict[str, Any]:
        container = _get_container(request)
        models: list[str] = []
        default_spec = f"{container.settings.llm.default_provider}:{container.settings.llm.default_model}"
        models.append(default_spec)
        for pname, prov in container.providers.providers.items():
            for m in await prov.list_models():
                spec = f"{pname}:{m}"
                if spec not in models:
                    models.append(spec)
        return {"default": default_spec, "models": models}

    @app.post("/v1/rag/ingest")
    async def trigger_ingest(
        request: Request, auth: AuthDep
    ) -> dict[str, int]:
        container = _get_container(request)
        if not (container.embedder and container.repos.vector):
            raise HTTPException(status_code=400, detail="RAG is disabled or vector store unavailable.")
        kdir = container.settings.base_dir / "data" / "knowledge"
        return await ingest_directory(
            directory=kdir,
            tenant_id=auth.tenant_id,
            embedder=container.embedder,  # type: ignore[arg-type]
            vector_repo=container.repos.vector,
            settings=container.settings,
        )

    return app
