
Step 1
```bash
agentic_ai on  main [!?] is 📦 v0.1.0 via 🐍 v3.14.4 took 2m27s
> uv run langgraph dev --port 2024 --host 0.0.0.0 --no-browser
```

Step 2
到 litellm admin ui 設定 
* Agents

Agent ID: <your-agent-id>
Agent Name: my-langgraph-agent
Display Name: my-langgraph-agent
URL: http://<your-host>:2024



Step 3 
```bash
agentic_ai on  main [!?] is 📦 v0.1.0 via 🐍 v3.14.4 took 2m27s
❯ curl -X POST http://<your-host>:4000/a2a/my-langgraph-agent/message/send \
        -H "Authorization: Bearer $LITELLM_API_KEY" \
        -H "Content-Type: application/json" \
        -d '{
      "jsonrpc": "2.0",
      "id": "test-001",
      "method": "message/send",
      "params": {
        "message": {
          "role": "user",
          "parts": [{"kind": "text", "text": "台北天氣如何？"}],
          "messageId": "msg-001"
        }
      }
    }'
{"id":"test-001","jsonrpc":"2.0","result":{"message":{"role":"agent","parts":[{"kind":"text","text":"台北目前的天氣是晴天，氣溫為 25°C。"}],"messageId":"1c4b58219d7d4798bfed98c52f66723d"}}}⏎
```


