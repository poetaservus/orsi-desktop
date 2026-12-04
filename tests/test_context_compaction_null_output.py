"""A rejected call followed by successful work must survive real compaction."""
from copy import deepcopy
import json
from threading import Event

import pytest

from app.agent.contracts import AgentRunStatus
from app.capabilities.contracts import CapabilityErrorCode
from app.conversation.recovery import recover_context_request
from app.conversation.store import ConversationStore
from app.inference.protocol import ModelResponse, native_chat_messages
from app.runtime.cancellation import CancellationSource
from app.settings.compaction import CompactionConfig
from tests.test_auto_compaction import summary_value
from tests.test_bounded_edit_recovery import RoomyScriptedModel, read, edit
from tests.test_context_recovery import CharacterModel, exchange


def unresolved_history():
    return {"role": "assistant", "content": "Unresolved historical work: " + "Historical planning. " * 1500}


def pressured_history(*, null_output=True, protected_size=0):
    messages = [{'role':'system','content':'Exact policy'},
        {'role':'user','content':'Preserve every requirement. ' + 'P'*protected_size}]
    rejected = exchange('rejected', 'unused')
    result = rejected[-1]['result']
    result.update(success=False, output=None, error=dict(code='invalid_arguments',message='Rejected exact edit.'))
    if not null_output:
        result.pop('output')
    messages.extend(rejected)
    for index in range(6):
        messages.extend(exchange(f'later-{index}', 'source evidence '*2200,index=index+1))
    return messages


@pytest.mark.parametrize('null_output', [True,False])
@pytest.mark.parametrize('openai_context', [False,True])
def test_natural_deep_compaction_preserves_null_or_omitted_failed_output(null_output,openai_context):
    messages = pressured_history(null_output=null_output)
    original = deepcopy(messages)
    model = CharacterModel(); model.context_length=12_000
    model.supports_openai_context=openai_context
    model.count_context_message_tokens=lambda values: len(json.dumps(values,separators=(',',':')))
    stages=[]
    recovered = recover_context_request(model,messages,stage_observer=stages.append)
    assert recovered.compacted and recovered.budget.fits
    assert messages == original
    assert recovered.messages[3] == original[3]
    assert [m for m in recovered.messages if 'capability_calls' in m] == [m for m in original if 'capability_calls' in m]
    assert len(recovered.messages) == len(original)
    assert stages[0]=='projection' and stages[-1]=='budget' and 'compaction' in stages
    assert [m for m in recovered.messages if m.get('role') in {'system','user'}] == original[:2]


def test_unfit_protected_context_returns_nonfit_budget_without_crashing_on_failed_receipt():
    messages=pressured_history(protected_size=30_000)
    model=CharacterModel(); model.context_length=20_000
    recovered=recover_context_request(model,messages)
    assert not recovered.budget.fits
    assert recovered.messages[:4] == messages[:4]


class PressureModel(RoomyScriptedModel):
    context_length=24_000
    max_response_tokens=512

    def __init__(self):
        super().__init__([], auto_review=False)
        self.token = None
        self.cancelled = Event()
        self.summaries = []
        self.summary = lambda: json.dumps(summary_value())

    def set_request_cancellation(self, token=None):
        self.token = token

    def cancel_current_request(self):
        self.cancelled.set()

    def respond(self, messages):
        assert self.token is not None
        self.token.raise_if_cancelled()
        self.summaries.append(deepcopy(messages))
        return self.summary()

    def respond_with_capabilities(self, messages, capabilities):
        assert self.token is not None
        self.token.raise_if_cancelled()
        return super().respond_with_capabilities(messages, capabilities)

    @staticmethod
    def count_message_tokens(messages):
        return sum(len(message['content']) for message in messages)


@pytest.fixture
def pressure_runtime(tmp_path):
    from app.agent.bootstrap import build_agent_runtime
    from app.settings.agent import AgentFeatureConfig
    from app.security.host_access import HostAccessPolicy
    portable=tmp_path/'portable'; portable.mkdir()
    model=PressureModel()
    policy=HostAccessPolicy.full_local(application_root=portable,user_home=tmp_path,acknowledged=True)
    runtime=build_agent_runtime(model,config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_read_text_enabled=True,filesystem_edit_text_enabled=True,full_local_read_enabled=True,
        context_recovery_enabled=True, auto_compaction=CompactionConfig(
            enabled=True, soft_threshold=0.8, target_fraction=0.65, summary_tokens=2048)),
        portable_root=portable,state_directory=portable/'state',host_access_policy=policy)
    runtime.set_tool_approval_required(False)
    def run(objective, *, history=(), **options):
        return runtime.run([*history, {'role':'user','content':objective}],session_id='session',turn_id='turn-1',
            portable_root=portable,allowed_read_roots=(tmp_path,),host_access_policy=policy,goal_request=objective,
            **options)
    try:
        yield runtime,model,run
    finally:
        runtime.shutdown()


def test_real_rejected_edit_then_success_deep_compaction_and_completion_keep_original_receipts(tmp_path,pressure_runtime):
    runtime,model,run=pressure_runtime
    path=tmp_path/'flag.txt'; path.write_text('enabled=false\n')
    evidence=[]
    for index in range(4):
        target=tmp_path/f'evidence-{index}.txt'; target.write_text(f'Evidence {index}\n'+'independent source '*1800)
        evidence.append(target)
    reply = 'Changed the flag and read the requested evidence.'
    responses=[edit(1,path,'missing target','enabled=true'), read(2,path,max_bytes=65536,max_lines=1000),
        edit(3,path,'enabled=false','enabled=true'),read(4,path,max_bytes=65536,max_lines=1000),
        *[read(index+5,target,max_bytes=65536,max_lines=1000) for index,target in enumerate(evidence)],
        ModelResponse.text(reply)]
    model.responses=list(responses)
    objective='Change enabled=false to enabled=true in flag.txt, read the evidence files, and report completion.'
    protected = {"role": "user", "content": "Keep all four evidence files unchanged."}
    # Projection shortens large tool results and ordinary old replies. Open
    # historical work reaches the separate structured summary boundary.
    history = [protected, unresolved_history()]
    outcome=run(objective, history=history)
    mutations=[item for item in outcome.settled_calls if item.call.capability=='filesystem.edit_text']
    assert outcome.status==AgentRunStatus.COMPLETED,(outcome.status,outcome.context_compactions,
        [(item.call.capability,item.result.success,item.result.error.message if item.result.error else None)
            for item in outcome.settled_calls])
    assert outcome.context_compactions>0
    assert model.summaries and outcome.context_projections > 0
    assert outcome.last_compaction.after_tokens < outcome.last_compaction.before_tokens
    assert 'enabled=true' in path.read_text() and 'enabled=false' not in path.read_text()
    assert [item.result.success for item in mutations]==[False,True]
    assert mutations[0].result.output is None
    assert mutations[0].result.error.code==CapabilityErrorCode.INVALID_ARGUMENTS
    assert len(outcome.settled_calls) == 8 and len(model.requests) == 9 and not model.responses
    assert outcome.assistant_text == reply
    assert all(protected in request and {"role": "user", "content": objective} in request
               for request in model.requests)
    for request in model.requests:
        native_chat_messages(request,runtime.registry.model_definitions())
    failures = [message["result"] for request in model.requests for message in request
                if message.get("role") == "capability"
                and message["result"]["call_id"] == mutations[0].result.call_id]
    assert failures and all(receipt == mutations[0].result.model_dump(mode="json") for receipt in failures)
    # The summary can fold old exchanges into scoped receipt evidence.
    summary_receipts = [receipt for request in model.summaries
                        for receipt in json.loads(request[-1]["content"])["receipts"]]
    assert any(receipt["call_id"] == mutations[0].result.call_id
               and receipt["success"] is False and receipt["error"] == "invalid_arguments"
               for receipt in summary_receipts)
    # Durable results keep full original source; projection modifies request copies only.
    last_read=outcome.settled_calls[-1].result
    assert len(last_read.output['text'])>30_000 and 'context_projection' not in last_read.metadata
    store=ConversationStore(tmp_path/'completed.json'); turn=store.begin_turn(objective)
    store.finish_turn(turn,outcome)
    restored=ConversationStore(store.path).turns()[0]
    assert restored.settled_calls==list(outcome.settled_calls)
    assert restored.outcome.status==AgentRunStatus.COMPLETED


def test_genuinely_unfit_request_stops_as_context_limit(pressure_runtime):
    runtime,model,run=pressure_runtime
    # Protected user requirements cannot be trimmed for admission.
    model.responses=[ModelResponse.text('Must not be sent')]
    outcome=run('Exact user requirement: '+'R'*40_000)
    assert outcome.status==AgentRunStatus.CONTEXT_LIMIT,outcome
    assert outcome.capability_calls==0 and len(model.requests)==0
    assert outcome.context_compactions == 0 and outcome.compaction_failures == 1
    assert not model.summaries and model.responses


@pytest.mark.parametrize("cancel", [False, True], ids=["malformed", "cancelled"])
def test_uncommitted_summary_preserves_protected_history(pressure_runtime, cancel):
    _, model, run = pressure_runtime
    source = CancellationSource()
    objective = "Keep the original files unchanged."
    history = [{"role": "user", "content": "Keep evidence files unchanged."}, unresolved_history()]
    original = deepcopy(history)

    def summarize():
        if cancel:
            source.cancel()
            assert model.cancelled.wait(1.0), "Provider cancellation hook was not called"
            model.token.raise_if_cancelled()
        return "invalid summary JSON"

    model.summary = summarize
    model.responses = [ModelResponse.text("Must not be sent")]
    outcome = run(objective, history=history, cancellation=source.token)
    assert outcome.status == (AgentRunStatus.CANCELLED if cancel else AgentRunStatus.CONTEXT_LIMIT)
    assert len(model.summaries) == 1 and not model.requests
    assert (model.cancelled.is_set(), model.token) == (cancel, None)
    assert outcome.context_compactions == 0 and outcome.last_compaction is None
    summary_input = json.loads(model.summaries[0][-1]["content"])
    assert summary_input["original_objective"] == objective
    assert summary_input["recent_user_messages"] == [history[0]["content"]]
    assert history == original
