# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evidence-based context compaction; complete messages remain in conversation.json."""
import json
import re


def _object(text):
    for value in [text, *re.findall(r'```(?:json)?\s*([\s\S]*?)```', text)]:
        try:
            result = json.loads(value)
            if isinstance(result, dict): return result
        except (TypeError, ValueError): pass
    return {}


def conversation_context(history, max_chars=160000):
    start = len(history)
    used = 0
    for index in range(len(history)-1, -1, -1):
        size = len(history[index]['text'])
        if used + size > max_chars and start < len(history): break
        start = index; used += size
    from avo_vla.agent.experiment_client import parse_tool_calls
    facts = []
    for index, message in enumerate(history[:start]):
        text = message['text']
        if message['role'] == 'model':
            for call in parse_tool_calls(text):
                if not isinstance(call.args, dict): continue
                detail = {k:v for k,v in call.args.items() if k in {
                    'candidate_id','hypothesis','change','reason','path','query','description','applicability','limitations'}}
                if call.name in {'write_notebook','complete_skill'}:
                    detail['note'] = 'Authored content is retained in this archived message; use read_session.'
                if detail: facts.append({'message':index,'source':'agent proposal', 'tool':call.name,'detail':detail})
        elif 'Latest tool result: ' in text:
            result = _object(text.split('Latest tool result: ',1)[1])
            batch = result.get('tool_results')
            for item in ([r.get('result', r) for r in batch if isinstance(r, dict)] if isinstance(batch, list) else [result]):
                item = item.get('last_result', item) if isinstance(item, dict) else {}
                if not isinstance(item, dict): continue
                detail = {k:v for k,v in item.items() if k in {
                    'candidate_id','valid','error','error_scope','accepted','reason','gains','regressions',
                    'protected_regressions','metrics','phase','skill_id','skill_completion','records'}}
                if detail: facts.append({'message':index,'source':'tool evidence','detail':detail})
    # Drop repeated identical facts, preserving their earliest source pointer.
    unique = []; seen = set()
    for fact in facts:
        key = json.dumps({k:v for k,v in fact.items() if k!='message'},sort_keys=True,default=str)
        if key not in seen: unique.append(fact);seen.add(key)
    memory = {'archived_messages': start, 'facts': unique, 'recent_start':start,
              'note':'Agent proposals are not verified facts. Exact text/images remain in conversation.json and read_session.'}
    # Keep complete evidence entries, favoring observed evaluations over proposals.
    prompt_facts=[]; size=0
    for fact in sorted(unique,key=lambda f:(f['source']!='tool evidence',f['message'])):
        length=len(json.dumps(fact,default=str))
        if size+length<=64000:prompt_facts.append(fact);size+=length
    summary={**memory,'facts':sorted(prompt_facts,key=lambda f:f['message']),
             'omitted_fact_count':len(unique)-len(prompt_facts)}
    return history[start:], memory, json.dumps(summary,ensure_ascii=False,default=str)
