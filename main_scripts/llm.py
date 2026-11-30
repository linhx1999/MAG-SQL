import sys
import json
import time

import openai
import os
import math
from main_scripts import cost_log


# OpenAI-compatible endpoint configuration.
API_Key = os.environ.get("OPENAI_API_KEY", "EMPTY")
Base_url = os.environ.get("OPENAI_API_BASE", "http://127.0.0.1:8000/v1")
MODEL_NAME = os.environ.get("MODEL_NAME", "Ministral-3-14B-Reasoning-2512")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "16384"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.1"))
if not math.isfinite(TEMPERATURE) or not 0 <= TEMPERATURE <= 2:
    raise ValueError("TEMPERATURE must be a finite number between 0 and 2")
MAX_TRY = 5
REQUEST_TIMEOUT = 120.0


class ServiceError(RuntimeError):
    """Infrastructure failure; this question remains retryable."""


# 用来传递外面的字典进来
world_dict = {}

log_path = None
api_trace_json_path = None
total_prompt_tokens = 0
total_response_tokens = 0


def init_log_path(my_log_path):
    global total_prompt_tokens
    global total_response_tokens
    global log_path
    global api_trace_json_path
    log_path = my_log_path
    total_prompt_tokens = 0
    total_response_tokens = 0
    dir_name = os.path.dirname(log_path) or "."
    os.makedirs(dir_name, exist_ok=True)

    # 另外一个记录api调用的文件
    api_trace_json_path = os.path.join(dir_name, 'api_trace.json')


def api_func(prompt:str):
    global MODEL_NAME
    print(f"\nUse OpenAI model: {MODEL_NAME}\n")

    with openai.OpenAI(
        api_key=API_Key, base_url=Base_url, timeout=REQUEST_TIMEOUT, max_retries=0
    ) as client:
        response = cost_log.request(client.chat.completions.create,
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            n=1,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )

    choice = response.choices[0]
    content = choice.message.content
    if content is None or (choice.finish_reason != "length" and not content.strip()):
        raise ValueError("Model returned empty content")
    text = content.strip()
    prompt_token = (response.usage.prompt_tokens if response.usage else None)
    response_token = (response.usage.completion_tokens if response.usage else None)
    

    return text, prompt_token, response_token


def safe_call_llm(input_prompt, **kwargs) -> str:
    """
    Return model content; retry transient failures up to MAX_TRY attempts.
    Service failures propagate separately.
    """
    global MODEL_NAME
    global log_path
    global api_trace_json_path
    global total_prompt_tokens
    global total_response_tokens
    global world_dict

    cost_log.begin_call(kwargs)
    for i in range(MAX_TRY):
        try:
            if log_path is None:
                # print(input_prompt)
                sys_response, prompt_token, response_token = api_func(input_prompt)
                print(f"\nsys_response: \n{sys_response}")
                print(f'\n prompt_token,response_token: {prompt_token} {response_token}\n')
            else:
                # check log_path and api_trace_json_path is not None
                if (log_path is None) or (api_trace_json_path is None):
                    raise FileExistsError('log_path or api_trace_json_path is None, init_log_path first!')
                with open(log_path, 'a+', encoding='utf8') as log_fp, open(api_trace_json_path, 'a+', encoding='utf8') as trace_json_fp:
                    print('\n' + f'*'*20 +'\n', file=log_fp)
                    print(input_prompt, file=log_fp)
                    print('\n' + f'='*20 +'\n', file=log_fp)
                    sys_response, prompt_token, response_token = api_func(input_prompt)
                    print(sys_response, file=log_fp)
                    print(f'\n prompt_token,response_token: {prompt_token} {response_token}\n', file=log_fp)

                    if len(world_dict) > 0:
                        world_dict = {}
                    
                    if len(kwargs) > 0:
                        world_dict = {}
                        for k, v in kwargs.items():
                            world_dict[k] = v
                    # prompt response to world_dict
                    world_dict['response'] = '\n' + sys_response.strip() + '\n'
                    world_dict['input_prompt'] = input_prompt.strip() + '\n'

                    world_dict['prompt_token'] = prompt_token
                    world_dict['response_token'] = response_token
                    

                    total_prompt_tokens += prompt_token or 0
                    total_response_tokens += response_token or 0

                    world_dict['cur_total_prompt_tokens'] = total_prompt_tokens
                    world_dict['cur_total_response_tokens'] = total_response_tokens

                    # world_dict to json str
                    world_json_str = json.dumps(world_dict, ensure_ascii=False)
                    print(world_json_str, file=trace_json_fp)

                    world_dict = {}
                    world_json_str = ''

                    print(f'\n total_prompt_tokens,total_response_tokens: {total_prompt_tokens} {total_response_tokens}\n', file=log_fp)
                    print(f'\n total_prompt_tokens,total_response_tokens: {total_prompt_tokens} {total_response_tokens}\n')
            return sys_response
        except Exception as ex:
            status = getattr(ex, "status_code", None)
            service = isinstance(ex, openai.APIError)
            retryable = isinstance(ex, openai.APIConnectionError) or status == 429 or (
                isinstance(status, int) and status >= 500
            )
            if service and (not retryable or i == MAX_TRY - 1):
                raise ServiceError(type(ex).__name__) from None
            print(type(ex).__name__)
            print(f'Request {MODEL_NAME} failed. try {i} times. Sleep 10 secs.')
            time.sleep(10)

    raise ValueError('safe_call_llm error!')


if __name__ == "__main__":
    res = safe_call_llm('你能做好Text-to-SQL的任务嘛？')
    print(res)
