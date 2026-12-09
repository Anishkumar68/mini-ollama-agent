"""Locust load test targeting SSE chat streaming and readiness SLOs."""

from __future__ import annotations

import uuid

from locust import HttpUser, between, task


class ChatbotSSEUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        self.session_id = uuid.uuid4().hex[:12]

    @task(1)
    def health(self) -> None:
        self.client.get("/health/ready")

    @task(4)
    def chat_stream(self) -> None:
        with self.client.post(
            "/v1/chat/stream",
            json={"session_id": self.session_id, "message": "Summarize project status"},
            stream=True,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            body = resp.content.decode("utf-8", errors="ignore")
            if "event: done" not in body:
                resp.failure("Stream ended without done event")
            else:
                resp.success()
