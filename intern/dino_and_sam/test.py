import base64, mimetypes, pathlib, json, glob, csv, time, os
from openai import OpenAI
from openai import OpenAIError, RateLimitError

# jsonschema と attrs の依存チェック
try:
    import jsonschema
    from jsonschema import ValidationError
except ImportError as e:
    raise ImportError(
        "jsonschema またはその依存ライブラリ attrs が見つかりません。"
        "\n`pip install jsonschema attrs` を実行してから再度お試しください。"
    ) from e

# OpenAI クライアントの初期化（直接 API キーを埋め込み）
client = OpenAI(api_key="YOUR_API_KEY_HERE")  # ← ここに直接 API キーを設定

# JSON Schema 定義
OBJECTS_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "minItems": 20,
            "items": {"type": "string"}
        }
    },
    "required": ["objects"],
    "additionalProperties": False
}

# OpenAI Functions 機能用関数定義
functions = [
    {
        "name": "extract_objects",
        "description": "Extracts a list of object names from the user prompt and attached image.",
        "parameters": OBJECTS_SCHEMA
    }
]

# ユーティリティ: 画像を data URL に変換
def to_data_url(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    if not mime or not mime.startswith("image/"):
        raise ValueError("png / jpg の画像だけにしてください")
    b64 = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
    return f"data:{mime};base64,{b64}"

# プロンプト定義（背景要素を絶対に列挙しない）
prompt = (
    "Please list every object name that appears in the attached image.\n"
    "Write each object name in English.\n"
    "Do **not** use parentheses.\n"
    "Include at least **20** object names (20 or more).\n"
    "Under no circumstances include objects that occupy large areas of the image — "
    "such as the floor, the sky, walls, or other background elements.\n"
    "Do not repeat identical names; for example, “a cat” and “cat” refer to the same noun, so list it simply as \"cat\"."
)

image_paths = glob.glob("未使用画像/*.png")
max_retries = 10

with open("label_name_schema.csv", "a", newline="") as fp:
    writer = csv.writer(fp)

    for img in image_paths:
        img_url = to_data_url(img)
        attempts = 0

        while attempts < max_retries:
            try:
                # 関数呼び出しを強制するリクエスト
                resp = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant who replies only with valid JSON."},
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": img_url, "detail": "high"}}
                        ]}
                    ],
                    functions=functions,
                    function_call={"name": "extract_objects"},
                    max_tokens=300,
                    temperature=0
                )

                # 使用トークン数の表示
                usage = resp.usage if hasattr(resp, "usage") else resp["usage"]
                print(f"[USAGE] prompt_tokens: {usage.prompt_tokens if hasattr(usage, 'prompt_tokens') else usage['prompt_tokens']}, "
                      f"completion_tokens: {usage.completion_tokens if hasattr(usage, 'completion_tokens') else usage['completion_tokens']}, "
                      f"total_tokens: {usage.total_tokens if hasattr(usage, 'total_tokens') else usage['total_tokens']}")

                choice = resp.choices[0]
                # function_call があればそちらの arguments を取得
                if getattr(choice.message, 'function_call', None):
                    content = choice.message.function_call.arguments
                else:
                    content = choice.message.content

                if content is None:
                    raise ValueError(f"empty content (finish_reason={choice.finish_reason})")

                # JSON 文字列を辞書に変換
                data = json.loads(content)

                # JSON Schema でバリデーション（ダブルチェック）
                try:
                    jsonschema.validate(instance=data, schema=OBJECTS_SCHEMA)
                except ValidationError as ve:
                    raise ValueError(f"JSON schema validation error: {ve.message}")

                objects = data["objects"]

                # 成功時は CSV に書き込み
                writer.writerow([img, *objects])
                print(f"[OK] {img} -> {len(objects)} objs, ex: {objects[:5]} …")
                break

            except (json.JSONDecodeError, ValueError, OpenAIError) as e:
                attempts += 1
                if attempts >= max_retries:
                    print(f"[SKIP] {img} : {e}")
                else:
                    wait = 2  # 固定で 2 秒待機
                    print(f"[RETRY {attempts}/{max_retries}] {img} : {e} → wait {wait}s")
                    time.sleep(wait)
