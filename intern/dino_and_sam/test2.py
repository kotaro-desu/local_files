from openai import OpenAI
client = OpenAI(api_key="YOUR_API_KEY_HERE")                      # ← api_key を明示するなら OpenAI(api_key="…")
           # OPENAI_API_KEY は環境変数で

for m in client.models.list().data:
    if "gpt-4" in m.id or "gpt-4o" in m.id:
        print(m.id)
