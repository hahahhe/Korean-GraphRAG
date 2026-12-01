import json
import time

from ollama import Client

#MODEL = "exaone3.5:7.8b"
MODEL = "qwen3.5:9b-q4_k_M"
OPTIONS = {
    "temperature": 0,
    "num_ctx": 8192, #4096,
    "num_predict": 4096 #1536
}
THINKING_CONFIG = {
    "entity_extraction": False,
    "relation_extraction": True
}
client = Client(host="http://127.0.0.1:11434")

def generate(prompt, schema, *, recorder, stage):
    json_schema = schema.model_json_schema()
    call = recorder.begin_call(
        stage=stage,
        model=MODEL,
        options=OPTIONS,
        prompt=prompt,
        schema=json_schema
    )
    start = time.perf_counter()

    thinking = THINKING_CONFIG.get(stage, False)

    try:
        response = client.chat(
            model=MODEL,
            messages=[{"role":"user", "content":prompt}],
            format=json_schema,
            options=OPTIONS,
            think=False,
            stream=False
        )

        content = response.message.content

        recorder.end_call(
            call,
            raw_response=content,
            input_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            done_reason=response.done_reason,
            elapsed_sec=round(
                time.perf_counter() - start, 3
            )
        )
        
        if response.done_reason == "length":
            print(f"Stage: {stage}")
            print(f"Done reason: {response.done_reason}")
            print(f"Input tokens: {response.prompt_eval_count}")
            print(f"Output tokens: {response.eval_count}")
    
            print("\n=== Thinking ===")
            print(response.message.thinking)
    
            print("\n=== Content ===")
            print(response.message.content)
            raise ValueError("LLM truncated")
        
        content = response.message.content

        if not content:
            raise ValueError("No LLM Response")

        result = json.loads(content)

        recorder.end_call(
            call,
            parsed_response=result,
            status="completed"
        )

        return result
    except Exception as error:
        recorder.end_call(
            call,
            status="failed",
            error=str(error),
            elapsed_sec=round(
                time.perf_counter() - start, 3
            )
        )

        raise