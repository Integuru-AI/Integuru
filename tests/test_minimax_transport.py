"""Exercise the provider through the real SDK with an offline HTTP transport."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from integuru.util.LLM import LLMSingleton


class TestMiniMaxTransport(unittest.TestCase):
    def setUp(self):
        self.addCleanup(LLMSingleton.set_provider, "openai")
        env = patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        LLMSingleton.set_provider("minimax")
        self.requests = []
        self.message = {"role": "assistant", "content": "ok"}

        def respond(request):
            self.requests.append((str(request.url), json.loads(request.content)))
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "test-completion",
                    "object": "chat.completion",
                    "created": 0,
                    "model": self.requests[-1][1]["model"],
                    "choices": [
                        {"index": 0, "message": self.message, "finish_reason": "stop"}
                    ],
                },
            )

        transport = httpx.MockTransport(respond)
        interception = patch.object(httpx.HTTPTransport, "handle_request", transport.handle_request)
        interception.start()
        self.addCleanup(interception.stop)

    def assert_model_request(self, model):
        url, payload = self.requests[-1]
        self.assertEqual(url, "https://api.minimax.io/v1/chat/completions")
        self.assertEqual(payload["model"], model)
        self.assertNotIn("service_tier", payload)
        self.assertNotIn("reasoning_split", payload)
        self.assertNotIn("thinking", payload)
        self.assertNotIn("reasoning_effort", payload)

    def test_default_and_code_generation_models(self):
        LLMSingleton.get_instance().invoke("Analyze this request")
        self.assert_model_request("MiniMax-M3.1-Flash")
        LLMSingleton.switch_to_alternate_model().invoke("Generate the code")
        self.assert_model_request("MiniMax-M3")

    def test_explicit_model_ids_are_preserved(self):
        for model in ("MiniMax-M3", "MiniMax-M2.7", "custom-model"):
            with self.subTest(model=model):
                LLMSingleton.set_default_model(model)
                LLMSingleton.get_instance().invoke("Use my selected model")
                self.assert_model_request(model)

    def test_function_calling_round_trip(self):
        function = {
            "name": "identify_url",
            "description": "Identify the action URL",
            "parameters": {"type": "object", "properties": {}},
        }
        self.message = {
            "role": "assistant",
            "content": "<think>Inspect the request</think>",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "identify_url", "arguments": "{}"},
            }],
        }
        response = LLMSingleton.get_instance().invoke(
            "Identify the URL", functions=[function], function_call={"name": "identify_url"}
        )
        self.assert_model_request("MiniMax-M3.1-Flash")
        payload = self.requests[-1][1]
        self.assertNotIn("functions", payload)
        self.assertNotIn("function_call", payload)
        self.assertEqual(payload["tools"], [{"type": "function", "function": function}])
        self.assertEqual(payload["tool_choice"], {
            "type": "function", "function": {"name": "identify_url"}
        })
        self.assertEqual(response.additional_kwargs["function_call"], {
            "name": "identify_url", "arguments": "{}"
        })
        self.assertEqual(response.content, "")

    def test_message_content_and_tool_history_are_preserved(self):
        content = [
            {"type": "text", "text": "Inspect this request"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        ]
        LLMSingleton.get_instance().invoke([
            HumanMessage(content=content),
            AIMessage(content="Inspecting", tool_calls=[{
                "id": "call_1", "name": "identify_url", "args": {}
            }]),
            ToolMessage(content="https://example.com/action", tool_call_id="call_1"),
        ])
        payload = self.requests[-1][1]
        self.assertEqual(payload["messages"][0]["content"], content)
        self.assertEqual(payload["messages"][1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(payload["messages"][2], {
            "role": "tool", "content": "https://example.com/action", "tool_call_id": "call_1"
        })

    def test_explicit_flash_effort_is_serialized(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            with self.subTest(effort=effort):
                LLMSingleton.get_instance().invoke("Analyze this request", reasoning_effort=effort)
                self.assertEqual(self.requests[-1][1]["reasoning_effort"], effort)
