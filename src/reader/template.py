# SPDX-License-Identifier: Apache-2.0
CHAT_TEMPLATE = """\
{{- bos_token -}}
{%- if reasoning_effort is defined and reasoning_effort is not none -%}
    {%- set effort = reasoning_effort -%}
{%- elif enable_thinking is defined and not enable_thinking -%}
    {%- set effort = 'low' -%}
{%- else -%}
    {%- set effort = 'high' -%}
{%- endif -%}
{%- if effort in ['none', 'minimal'] -%}
    {%- set effort = 'low' -%}
{%- endif -%}
{%- set ns = namespace(first_user=true) -%}
{%- for message in messages -%}
    {%- if message['role'] == 'system' -%}
        {{- '[SYSTEM_PROMPT]' -}}
        {%- if message['content'] is string -%}
            {{- message['content'] -}}
        {%- elif message['content'] is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/SYSTEM_PROMPT]' -}}
    {%- elif message['role'] == 'user' -%}
        {%- if ns.first_user -%}
            {%- if tools is defined and tools -%}
                {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]' -}}
            {%- set ns.first_user = false -%}
        {%- endif -%}
        {{- '[INST]' -}}
        {%- if message['content'] is string -%}
            {{- message['content'] -}}
        {%- elif message['content'] is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'image' or chunk['type'] == 'image_url' -%}
                    {{- '[IMG]' -}}
                {%- elif chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif message['role'] == 'assistant' -%}
        {%- if message.get('reasoning_content') -%}
            {{- '[THINK]' + message['reasoning_content'] + '[/THINK]' -}}
        {%- endif -%}
        {%- if message.get('content') is string and message['content'] -%}
            {{- message['content'] -}}
        {%- elif message.get('content') is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'thinking' -%}
                    {{- '[THINK]' + chunk['thinking'] + '[/THINK]' -}}
                {%- elif chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- if message.get('tool_calls') -%}
            {%- for tool_call in message['tool_calls'] -%}
                {%- set fn = tool_call['function'] if 'function' in tool_call else tool_call -%}
                {%- set args = fn['arguments'] if fn['arguments'] is string else (fn['arguments'] | tojson) -%}
                {{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' + args -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if not (loop.last and continue_final_message is defined and continue_final_message) -%}
            {{- eos_token -}}
        {%- endif -%}
    {%- elif message['role'] == 'tool' -%}
        {{- '[TOOL_RESULTS]' -}}
        {%- if message['content'] is string -%}
            {{- message['content'] -}}
        {%- elif message['content'] is iterable -%}
            {%- for chunk in message['content'] -%}
                {%- if chunk['type'] == 'image' or chunk['type'] == 'image_url' -%}
                    {{- '[IMG]' -}}
                {%- elif chunk['type'] == 'text' -%}
                    {{- chunk['text'] -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/TOOL_RESULTS]' -}}
    {%- endif -%}
{%- endfor -%}
"""
