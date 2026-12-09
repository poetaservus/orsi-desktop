"""Replacement-provider replay through real tools, journal and profileless chat."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.engine import InferenceEngine
from app.inference.protocol import ModelResponse, ModelCapabilityCall
from app.inference.completion import CompletionMetadata
from app.security.host_access import HostAccessPolicy
from app.security.permissions import ApprovalStatus
from app.settings.agent import AgentFeatureConfig
from app.state.storage import JsonStore
from app.orchestration.store import RunStore, RunStateUnavailable, command_identity

class Replay(InferenceEngine):
    mode="cloud"
    context_length=128000
    def __init__(self,responses):
        self.responses=iter(responses); self.requests=[]; self.closed=False
    def respond(self,messages):
        raise AssertionError("The real tool interface must be used")
    def set_request_cancellation(self,token=None):self.token=token
    def cancel_current_request(self):pass
    def close(self):self.closed=True
    def respond_with_capabilities(self,messages,capabilities):
        self.requests.append((messages,capabilities))
        assert all(not d.name.startswith(("office.","office_v2.","task.")) for d in capabilities)
        item=next(self.responses)
        return item(messages) if callable(item) else item

def call(name,args,identity="provider-call"):
    return ModelResponse.calls((ModelCapabilityCall(provider_call_id=identity,capability=name,arguments=args),))

@pytest.fixture
def harness(tmp_path):
    app=tmp_path/'application';app.mkdir()
    project=tmp_path/'project';project.mkdir()
    (project/'answer.txt').write_text('before',encoding='utf-8')
    state=app/'state'
    policy=HostAccessPolicy.full_local(application_root=app,user_home=tmp_path,acknowledged=True)
    config=AgentFeatureConfig(filesystem_stat_enabled=True,filesystem_read_text_enabled=True,
        filesystem_write_text_enabled=True,filesystem_edit_text_enabled=True,full_local_read_enabled=True)
    opened=[]
    def make(responses):
        model=Replay(responses)
        runtime=build_agent_runtime(model,config=config,portable_root=app,state_directory=state,host_access_policy=policy)
        runtime.set_approval_requester(lambda r:runtime.resolve_approval(r.approval_id,True))
        service=ConversationService(model,ConversationStore(state/'conversation.json'),agent_runtime=runtime,
            portable_root=app,allowed_read_roots=(tmp_path,),host_access_policy=policy)
        opened.append(service)
        return service,runtime,model
    yield make,app,project,state,policy
    for service in opened:service.shutdown()

def test_profileless_real_read_write_then_root_completion(harness):
    make,app,project,state,policy=harness
    path=project/'answer.txt'
    def after_read(messages):
        assert messages[-1]['role']=='capability' and messages[-1]['result']['success']
        assert path.read_text()=='before'
        return call('filesystem.write_text',{'path':str(path),'text':'after'},'write')
    def finish(messages):
        assert path.read_text()=='after' and messages[-1]['result']['success']
        return ModelResponse.text('Updated and checked the file.')
    service,runtime,model=make([call('filesystem.read_text',{'path':str(path)},'read'),after_read,finish])
    answer=service.run('finish this project please\n'+str(project))
    assert str(answer)=='Updated and checked the file.'
    assert service._turn_result.status==AgentRunStatus.COMPLETED
    assert len(service._turn_result.settled_calls)==2 and len(model.requests)==3
    assert service._turn_result.engine_schema=='orsi.t3-runtime.v1'
    assert not hasattr(service,'office_connection')
    stored=list((state/'runs_v2').glob('*.json'))
    assert len(stored)==1
    record=json.loads(stored[0].read_text())
    assert record['state']=='completed' and all(n['state']=='completed' for n in record['nodes'])
    assert len({n['node_id'] for n in record['nodes']})==2


def test_independent_file_reads_reach_the_next_model_request_together(harness):
    make, _, project, _, _ = harness
    calls = []
    for index in range(3):
        path = project / f"file-{index}.txt"
        path.write_text(f"sample {index}", encoding="utf-8")
        calls.append(ModelCapabilityCall(provider_call_id=f"read-{index}", capability="filesystem.read_text",
                                         arguments={"path": str(path)}))

    def finish(messages):
        results = messages[-3:]
        assert all(message["role"] == "capability" and message["result"]["success"] for message in results)
        for index, message in enumerate(results):
            assert f"sample {index}" in json.dumps(message["result"])
        return ModelResponse.text("I read the three files.")

    service, _, model = make([ModelResponse.calls(tuple(calls)), finish])
    assert service.run("Read the three synthetic files.") == "I read the three files."
    assert len(model.requests) == 2
    assert len(service.store.turns()[0].settled_calls) == 3


@pytest.mark.parametrize("stop", [None, "denied", "stale", "cancelled", "unknown"])
def test_cloud_edit_batch_preserves_approval_and_returns_nonterminal_failures(harness, monkeypatch, stop):
    from app.capabilities.contracts import CapabilityErrorCode, CapabilityExecutionError
    from app.runtime.cancellation import CancellationSource

    make, app, project, _, policy = harness
    paths = [project / f"edit-{index}.txt" for index in range(3)]
    for path in paths:
        path.write_text("before", encoding="utf-8")
    edits = tuple(ModelCapabilityCall(provider_call_id=f"edit-{index}", capability="filesystem.edit_text",
                                     arguments={"path": str(path), "old_text": "before", "new_text": "after"})
                  for index, path in enumerate(paths))

    def finish(messages):
        outputs = [message["result"] for message in messages if message["role"] == "capability"]
        if stop is None:
            assert all(item["success"] for item in outputs)
        else:
            assert outputs[0]["success"]
            assert outputs[1]["error"]["code"] == "permission_denied"
            assert outputs[2]["error"]["code"] == "not_dispatched" and not outputs[2]["success"]
        return ModelResponse.text("The remaining changes are blocked." if stop else "Done")

    _, runtime, model = make([ModelResponse.calls(edits), finish])
    approved = []
    control = CancellationSource()

    def approve(record):
        approved.append(Path(record.resource))
        if len(approved) == 2 and stop == "stale":
            paths[1].write_text("changed externally", encoding="utf-8")
        runtime.resolve_approval(record.approval_id, not (len(approved) == 2 and stop == "denied"))

    runtime.set_approval_requester(approve)
    if stop == "unknown":
        capability = runtime.registry.resolve("filesystem.edit_text")
        execute = capability.execute

        def uncertain_second(arguments, context):
            output = execute(arguments, context)
            if Path(arguments.path) == paths[1]:
                raise CapabilityExecutionError(CapabilityErrorCode.OUTCOME_UNKNOWN, "Synthetic uncertain write.")
            return output

        monkeypatch.setattr(capability, "execute", uncertain_second)

    def settle(_):
        if stop == "cancelled" and len(approved) == 2:
            control.cancel()

    result = runtime.run([{"role": "user", "content": "Update these three existing files."}],
                         **run_arguments(app, project, policy), cancellation=control.token, settled_observer=settle)
    assert paths[0].read_text() == "after"
    if stop is None:
        assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 2
        assert approved == paths
        assert len(result.settled_calls) == 3 and paths[2].read_text() == "after"
    else:
        if stop in {"denied", "stale"}:
            assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 2
            assert len(result.settled_calls) == 3 and result.settled_calls[-1].result.is_undispatched_refusal
        else:
            expected = AgentRunStatus.CANCELLED if stop == "cancelled" else AgentRunStatus.ACTION_OUTCOME_UNKNOWN
            assert result.status == expected and len(model.requests) == 1
            assert len(result.settled_calls) == 2
        assert approved == paths[:2]
        assert result.settled_calls[0].result.success and paths[2].read_text() == "before"
        if stop == "denied":
            assert paths[1].read_text() == "before"
        elif stop == "stale":
            assert paths[1].read_text() == "changed externally"
        else:
            assert paths[1].read_text() == "after"


@pytest.mark.parametrize("invalid", ["duplicate", "oversized", "mixed"])
@pytest.mark.parametrize("corrected", [False, True])
def test_invalid_cloud_edit_batch_retries_before_approval(harness, invalid, corrected):
    make, app, project, _, policy = harness
    target = project / "answer.txt"
    paths = [str(target), str(project / "other.txt")]
    if invalid == "duplicate":
        paths[1] = str(target).upper().replace("\\", "/")
    elif invalid == "oversized":
        paths.extend(str(project / f"other-{index}.txt") for index in range(2))
    edits = [ModelCapabilityCall(provider_call_id=f"edit-{index}", capability="filesystem.edit_text",
                                arguments={"path": path, "old_text": "before", "new_text": "after"})
             for index, path in enumerate(paths)]
    if invalid == "mixed":
        edits.append(call("filesystem.read_text", {"path": str(target)}, "read").capability_calls[0])
    reason = {"duplicate": "duplicate_target", "oversized": "too_many_edits", "mixed": "mixed_tools"}[invalid]
    approvals, activity = [], []

    def retry(messages):
        assert not approvals and target.read_text() == "before"
        assert messages[-1]["role"] == "system" and reason in messages[-1]["content"]
        assert not any("capability_calls" in message for message in messages)
        return ModelResponse.calls(tuple(edits[:1] if corrected else edits))

    _, runtime, model = make([ModelResponse.calls(tuple(edits)), retry, ModelResponse.text("Done")])

    def approve(record):
        approvals.append(Path(record.resource))
        runtime.resolve_approval(record.approval_id, True)

    runtime.set_approval_requester(approve)
    result = runtime.run([{"role": "user", "content": "Update the files."}],
                         **run_arguments(app, project, policy), activity_observer=activity.append)
    assert f"Edit batch rejected ({reason})." in activity
    if corrected:
        assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 3
        assert approvals == [target] and result.capability_calls == 1
        assert target.read_text() == "after"
    else:
        assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 3
        assert not approvals and result.capability_calls == 0
        assert reason in model.requests[-1][0][-1]["content"]
        assert target.read_text() == "before"

def test_new_chat_and_relaunch_do_not_collide_with_old_turn_one(harness):
    make,app,project,state,policy=harness
    service,runtime,model=make([ModelResponse.text('first'),ModelResponse.text('second')])
    first_session=service.store.session_id
    assert service.run('first task')=='first'
    service.new_session(preserve_history=True)
    assert service.store.session_id!=first_session
    assert service.run('second task')=='second'
    service.shutdown()
    service2,runtime2,model2=make([ModelResponse.text('third')])
    service2.new_session(preserve_history=True)
    assert service2.run('third task')=='third'
    assert len(list((state/'runs_v2').glob('*.json')))==3
    assert len(model2.requests)==1

def test_duplicate_command_returns_receipt_without_repeating_write(harness):
    make,app,project,state,policy=harness
    path=project/'answer.txt'
    service,runtime,model=make([call('filesystem.write_text',{'path':str(path),'text':'once'}),ModelResponse.text('done')])
    args=dict(session_id='same-chat',turn_id='turn-1',portable_root=app,allowed_read_roots=(project,),host_access_policy=policy)
    first=runtime.run([{'role':'user','content':'write once'}],**args)
    assert first.status==AgentRunStatus.COMPLETED and path.read_text()=='once'
    second=runtime.run([{'role':'user','content':'write once'}],**args)
    assert second==first and len(model.requests)==2
    runtime._cached_results.clear()
    third=runtime.run([{'role':'user','content':'write once'}],**args)
    assert third==first and len(model.requests)==2

def test_interrupted_receipt_never_replays_but_new_turn_works(harness):
    make,app,project,state,policy=harness
    service,runtime,model=make([ModelResponse.text('new request')])
    identity=command_identity('chat','turn-1')
    store=runtime._run_store_factory(identity);store.acquire();store.begin(identity);store.close()
    args=dict(session_id='chat',portable_root=app,allowed_read_roots=(project,),host_access_policy=policy)
    stopped=runtime.run([{'role':'user','content':'old'}],turn_id='turn-1',**args)
    assert stopped.status==AgentRunStatus.INCOMPLETE and not model.requests
    assert runtime.run([{'role':'user','content':'new'}],turn_id='turn-2',**args).status==AgentRunStatus.COMPLETED

def test_incomplete_provider_tool_response_never_dispatches(harness):
    make,app,project,state,policy=harness
    response=call('filesystem.write_text',{'path':str(project/'answer.txt'),'text':'bad'})
    response=response.model_copy(update={'completion':CompletionMetadata(finish_reason='length',interrupted=True)})
    service,runtime,model=make([response])
    result=runtime.run([{'role':'user','content':'write'}],session_id='chat',turn_id='turn-1',portable_root=app,
        allowed_read_roots=(project,),host_access_policy=policy)
    assert result.status==AgentRunStatus.INCOMPLETE and not result.settled_calls
    assert (project/'answer.txt').read_text()=='before'

def test_same_provider_call_id_across_new_read_runs_does_not_create_journal_records(harness):
    make,app,project,state,policy=harness
    read=call('filesystem.read_text',{'path':str(project/'answer.txt')},'reused')
    service,runtime,model=make([read,ModelResponse.text('one'),read,ModelResponse.text('two')])
    service.run('read once');service.run('read again')
    assert len(model.requests)==4
    # Read-only calls have no crash-ambiguous side effects, so the durable
    # journal is reserved for operations that can change external state.
    assert runtime.executor.journal.records == ()

def test_run_store_lease_rejects_concurrent_duplicate(tmp_path):
    identity=command_identity('chat','turn-1')
    a=RunStore(JsonStore(tmp_path/'run.json'),lock_path=tmp_path/'lease')
    b=RunStore(JsonStore(tmp_path/'run.json'),lock_path=tmp_path/'lease')
    a.acquire()
    try:
        a.begin(identity)
        with pytest.raises(RunStateUnavailable):b.acquire()
    finally:a.close();b.close()

def test_startup_without_profile_uses_new_runtime_and_no_office(tmp_path,monkeypatch):
    import app.startup as startup
    from app.inference.engine import InferenceUnavailable
    from app.settings.cloud import load_cloud_config
    from app.runtime.skills import SkillRegistry
    root=tmp_path/'application';root.mkdir()
    host_state=root/'state'
    monkeypatch.setattr(startup,'PATHS',SimpleNamespace(root=root,state=host_state,config=root/'config',models=root/'models'))
    monkeypatch.setattr(startup,'load_model_config',lambda:(_ for _ in ()).throw(InferenceUnavailable('No local model in this replay')))
    monkeypatch.setattr(startup,'load_cloud_config',lambda:load_cloud_config().model_copy(update={'default_mode':'cloud'}))
    model=Replay([ModelResponse.text('first boot'),ModelResponse.text('second boot')])
    monkeypatch.setattr(startup,'OpenAIResponsesInferenceEngine',lambda *a,**k:model)
    config=AgentFeatureConfig(filesystem_stat_enabled=True,full_local_read_enabled=True)
    service,_,error,inference=startup.build_application(agent_config_override=config,full_local_read_acknowledged=True,
        skill_registry_override=SkillRegistry(global_root=tmp_path/'skills'))
    try:
        assert service is not None and service.agent_runtime.engine_schema=='orsi.t3-runtime.v1'
        assert not hasattr(service,'office_connection')
        assert service.run('a normal request')=='first boot'
        service.new_session(preserve_history=True)
        assert service.run('another normal request')=='second boot'
    finally:service.shutdown()


def run_arguments(app, project, policy, turn="turn-1"):
    return dict(session_id="chat", turn_id=turn, portable_root=app,
                allowed_read_roots=(project,), host_access_policy=policy)


def test_cancellation_after_first_tool_keeps_it_and_stops_remaining_batch(harness):
    from app.runtime.cancellation import CancellationSource
    make, app, project, state, policy = harness
    control = CancellationSource()
    first = ModelCapabilityCall(provider_call_id="first", capability="filesystem.write_text",
        arguments={"path": str(project/"answer.txt"), "text": "settled"})
    second = ModelCapabilityCall(provider_call_id="second", capability="filesystem.write_text",
        arguments={"path": str(project/"second.txt"), "text": "must not run"})
    service, runtime, model = make([ModelResponse.calls((first, second))])
    result = runtime.run([{"role":"user", "content":"two writes"}], **run_arguments(app,project,policy),
        cancellation=control.token, settled_observer=lambda _:control.cancel())
    assert result.status == AgentRunStatus.CANCELLED
    assert len(result.settled_calls)==1 and (project/"answer.txt").read_text()=="settled"
    assert not (project/"second.txt").exists()
    assert len(model.requests)==1


def test_provider_cancel_releases_worker_and_allows_next_turn(harness):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from app.runtime.cancellation import CancellationSource
    make, app, project, state, policy = harness
    started = Event()
    service, runtime, model = make([])
    def blocked(messages, definitions):
        started.set()
        model.token.wait(5)
        return ModelResponse.text("late response")
    model.respond_with_capabilities = blocked
    control = CancellationSource()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(runtime.run, [{"role":"user","content":"cancel"}],
            **run_arguments(app,project,policy), cancellation=control.token)
        assert started.wait(2)
        control.cancel()
        result = future.result(timeout=4)
    assert result.status==AgentRunStatus.CANCELLED and not runtime._decision.poisoned
    model.respond_with_capabilities = lambda *args: ModelResponse.text("next task")
    assert runtime.run([{"role":"user","content":"next"}],
        **run_arguments(app,project,policy,"turn-2")).status==AgentRunStatus.COMPLETED


def test_denied_write_is_not_executed_and_error_reaches_provider(harness):
    make, app, project, state, policy = harness
    def answer(messages):
        assert messages[-1]["result"]["error"]["code"] == "permission_denied"
        return ModelResponse.text("The write was denied; the file was not changed.")
    service,runtime,model=make([call("filesystem.write_text",{"path":str(project/"answer.txt"),"text":"bad"}),answer])
    runtime.set_approval_requester(lambda record:runtime.resolve_approval(record.approval_id,False))
    result=runtime.run([{"role":"user","content":"write"}],**run_arguments(app,project,policy))
    assert result.status==AgentRunStatus.COMPLETED and not result.settled_calls[0].result.success
    assert (project/"answer.txt").read_text()=="before"


def test_storage_failure_after_tool_retains_settled_evidence(harness):
    make, app, project, state, policy = harness
    service,runtime,model=make([call("filesystem.write_text",{"path":str(project/"answer.txt"),"text":"written"}),ModelResponse.text("done")])
    store=RunStore()
    def cannot_finish(result):
        raise RunStateUnavailable("The final receipt could not be saved.")
    store.finish=cannot_finish
    runtime._run_store_factory=lambda _:store
    arguments = run_arguments(app, project, policy)
    messages = [{"role": "user", "content": "write"}]
    result = runtime.run(messages, **arguments)
    assert result.status == AgentRunStatus.COMPLETED and result.run_receipt_unavailable
    assert result.assistant_text == "done" and not result.completion.incomplete
    assert runtime.run(messages, **arguments) == result and len(model.requests) == 2
    assert len(result.settled_calls)==1 and (project/"answer.txt").read_text()=="written"
    assert runtime.last_host_failure=={"reason":"run_persistence"}


def test_configured_null_task_deadline_has_no_hidden_five_minute_cutoff(harness):
    make, app, project, state, policy = harness
    service,runtime,model=make([ModelResponse.text("completed after configured provider work")])
    moment=[0.0]
    runtime._clock=lambda:moment[0]
    def later(messages):
        moment[0]=301.0
        return ModelResponse.text("done")
    model.responses=iter([later])
    result=runtime.run([{"role":"user","content":"work"}],**run_arguments(app,project,policy))
    assert runtime.limits.overall_timeout_seconds is None and result.status==AgentRunStatus.COMPLETED


def test_uncertain_child_cannot_complete_parent(harness):
    from app.agent.feedback import failure_result
    from app.capabilities.contracts import CapabilityFailure, CapabilityErrorCode
    make, app, project, state, policy = harness
    service,runtime,model=make([ModelResponse.text("done")])
    done=runtime.run([{"role":"user","content":"work"}],**run_arguments(app,project,policy))
    store=RunStore();store.begin(command_identity("other","turn-1"))
    node=store.start_tool("filesystem.write_text","0"*64)
    store.settle_tool(node,failure_result(node,"filesystem.write_text",CapabilityFailure(
        code=CapabilityErrorCode.OUTCOME_UNKNOWN,message="Uncertain write.")))
    with pytest.raises(RunStateUnavailable):store.finish(done)


def test_observed_function_call_does_not_make_final_text_unsettled(harness):
    make, app, project, _, policy = harness
    path = project / "answer.txt"
    observed = CompletionMetadata(finish_reason="stop", observed_function_call=True)
    _, runtime, model = make([
        call("filesystem.stat", {"path": str(path)}),
        ModelResponse.text("The file is available.").model_copy(update={"completion": observed}),
    ])
    result = runtime.run([{"role": "user", "content": "Inspect the file."}], **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED and result.completion == observed
    assert len(model.requests) == 2 and len(result.settled_calls) == 1


def test_pending_and_dispatched_calls_are_visible_and_late_results_cannot_change_terminal_state():
    from app.agent.contracts import AgentRunResult

    store = RunStore()
    store.begin(command_identity("session", "turn"))
    first, second = store.start_tools((("filesystem.write_text", "a" * 64), ("filesystem.stat", "b" * 64)),
        message_id="response-example", call_ids=("call-one", "call-two"), pending=True)
    store.dispatch_tool(first)
    assert store.outstanding_tool_ids == (first, second)
    done = AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text="Done.",
                          steps=1, capability_calls=2, protocol_failures=0)
    with pytest.raises(RunStateUnavailable, match="Unsettled tool work"):
        store.finish(done)
    stopped = AgentRunResult(status=AgentRunStatus.CANCELLED, message="Cancelled.",
                             steps=1, capability_calls=2, protocol_failures=0)
    assert store.finish(stopped) == stopped
    assert store.finish(done) == stopped
    assert store.outstanding_tool_ids == (first,)
    assert [node.state for node in store.record.nodes] == ["running", "stopped"]
    with pytest.raises(RunStateUnavailable, match="terminal run"):
        store.stop_tool(first)


def test_actual_sdk_continuation_preserves_provider_items_and_returns_tool_result(tmp_path,monkeypatch):
    import httpx, openai
    from app.inference.openai_backend import OpenAIResponsesInferenceEngine
    from app.inference.openai_tools import responses_function_tools
    from app.settings.cloud import load_cloud_config
    from tests.test_openai_phase1 import response,sse_response
    app=tmp_path/"application";app.mkdir()
    project=tmp_path/"project";project.mkdir()
    path=project/"answer.txt";path.write_text("before")
    policy=HostAccessPolicy.full_local(application_root=app,user_home=tmp_path,acknowledged=True)
    config=AgentFeatureConfig(filesystem_stat_enabled=True,filesystem_write_text_enabled=True,full_local_read_enabled=True)
    bodies=[]
    def handle(request):
        body=json.loads(request.content);bodies.append(body)
        if len(bodies)==1:
            tool=next(t for t in body["tools"] if {"path","text"}.issubset(t["parameters"]["properties"]))
            args={key:None for key in tool["parameters"]["properties"]}
            args.update(path=str(path),text="after")
            return sse_response(response(output=[{"id":"fc_write","type":"function_call","call_id":"call_write",
                "name":tool["name"],"arguments":json.dumps(args),"status":"completed"}]))
        assert len(bodies)==2
        inputs=body["input"]
        assert any(item.get("id")=="fc_write" for item in inputs)
        result=next(item for item in inputs if item.get("type")=="function_call_output")
        assert result["call_id"]=="call_write" and json.loads(result["output"])["success"]
        assert path.read_text()=="after"
        return sse_response(response("Updated and checked."))
    transport=httpx.AsyncClient(transport=httpx.MockTransport(handle))
    client=openai.AsyncOpenAI(api_key="test-key-never-live",max_retries=0,http_client=transport)
    def http_factory(**kwargs):
        transport.event_hooks=kwargs["event_hooks"]
        return transport
    monkeypatch.setattr(openai,"DefaultAsyncHttpxClient",http_factory)
    monkeypatch.setattr(openai,"AsyncOpenAI",lambda **kwargs:client)
    model=OpenAIResponsesInferenceEngine(load_cloud_config(),api_key="test-key-never-live")
    runtime=build_agent_runtime(model,config=config,portable_root=app,state_directory=app/"state",host_access_policy=policy)
    runtime.set_approval_requester(lambda record:runtime.resolve_approval(record.approval_id,True))
    service=ConversationService(model,ConversationStore(app/"state"/"conversation.json"),agent_runtime=runtime,
        portable_root=app,allowed_read_roots=(project,),host_access_policy=policy)
    try:
        assert service.run("finish this project please\n"+str(project))=="Updated and checked."
        assert len(bodies)==2 and service._turn_result.status==AgentRunStatus.COMPLETED
    finally:service.shutdown()
    assert client.is_closed()


def test_offscreen_window_has_no_office_connector_and_worker_finishes(harness,monkeypatch):
    import os
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow
    from app.ui.worker import ConversationWorker
    make, app, project, state, policy = harness
    service,runtime,model=make([ModelResponse.text("normal task finished")])
    qt=QApplication.instance() or QApplication([])
    from app.inference.hybrid import HybridInferenceEngine
    from app.inference.openai_backend import OpenAIResponsesInferenceEngine
    from app.settings.cloud import load_cloud_config
    cloud=OpenAIResponsesInferenceEngine(load_cloud_config(),api_key="test-key-never-live")
    hybrid=HybridInferenceEngine(local=None,cloud=cloud,default_mode="cloud")
    window=MainWindow(service,"TEST",inference=hybrid)
    finished=[];failed=[]
    try:
        assert not hasattr(window.settings_panel,"office_controls")
        worker=ConversationWorker(service,"finish this project please\n"+str(project))
        worker.finished.connect(finished.append);worker.failed.connect(failed.append)
        worker.run();qt.processEvents()
        assert finished==["normal task finished"] and not failed
    finally:
        window.close();hybrid.close();qt.processEvents()


def test_encrypted_tool_receipts_update_only_the_changed_record(tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession

    vault = Vault.create(tmp_path / "profile", b"synthetic-t3-password")
    session = ProfileSession(vault)
    try:
        path = session.storage_path("state/runs_v2/receipt.json")
        store = RunStore(JsonStore(path))
        identity = command_identity("synthetic-conversation", "turn-1")
        assert store.begin(identity)
        first = store.start_tool("filesystem.read", "0" * 64)
        second = store.start_tool("filesystem.read", "1" * 64)
        root_version = vault.record_version(path.key)
        first_version = vault.record_version((path / "nodes" / "0").key)

        store.stop_tool(second)

        assert vault.record_version(path.key) == root_version
        assert vault.record_version((path / "nodes" / "0").key) == first_version
        reopened = RunStore(JsonStore(path))
        assert not reopened.begin(identity)
        assert reopened.record == store.record
        assert [(node.node_id, node.state) for node in reopened.record.nodes] == [
            (first, "running"), (second, "stopped")
        ]

        legacy_path = session.storage_path("state/runs_v2/legacy.json")
        JsonStore(legacy_path).save(store.record.model_dump(mode="json"))
        legacy = RunStore(JsonStore(legacy_path))
        assert not legacy.begin(identity)
        assert legacy.record == store.record
    finally:
        session.lock()


def test_encrypted_profile_receipts_replay_then_clear_on_lock(tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    app=tmp_path/"application";app.mkdir()
    project=tmp_path/"project";project.mkdir()
    vault=Vault.create(tmp_path/"private-profile",b"synthetic-t3-password")
    session=ProfileSession(vault)
    model=Replay([ModelResponse.text("PRIVATE-T3-RESULT")])
    policy=HostAccessPolicy.full_local(application_root=app,user_home=tmp_path,acknowledged=True)
    runtime=build_agent_runtime(model,config=AgentFeatureConfig(filesystem_stat_enabled=True,full_local_read_enabled=True),
        portable_root=app,state_directory=app/"state",host_access_policy=policy,
        journal_path=session.storage_path("state/capability_journal_v1.json"))
    try:
        args=run_arguments(app,project,policy)
        first=runtime.run([{"role":"user","content":"PRIVATE-T3-REQUEST"}],**args)
        assert first.status==AgentRunStatus.COMPLETED
        runtime._cached_results.clear()
        assert runtime.run([{"role":"user","content":"PRIVATE-T3-REQUEST"}],**args)==first
        assert len(model.requests)==1
        session.lock()
        for file in (tmp_path/"private-profile").rglob("*"):
            if file.is_file():
                assert b"PRIVATE-T3" not in file.read_bytes()
        session.lock()
        assert not runtime._cached_results and runtime._closed.is_set()
        assert runtime.run([{"role":"user","content":"new"}],**args).status==AgentRunStatus.INCOMPLETE
    finally:
        runtime.shutdown();session.lock()


def test_configured_deadline_remains_enforced(harness):
    make,app,project,state,policy=harness
    service,runtime,model=make([])
    runtime.limits=runtime.limits.model_copy(update={"overall_timeout_seconds":1.0})
    moment=[0.0];runtime._clock=lambda:moment[0]
    def later(messages):
        moment[0]=2.0
        return ModelResponse.text("late")
    model.responses=iter([later])
    result=runtime.run([{"role":"user","content":"work"}],**run_arguments(app,project,policy))
    assert result.status==AgentRunStatus.TIMED_OUT
    assert result.completion.local_stop_reason=="timed_out"


def test_model_completion_can_follow_the_former_request_budget(harness):
    make,app,project,state,policy=harness
    service,runtime,model=make([call("filesystem.read_text",{"path":str(project/"answer.txt")}), ModelResponse.text("Done")])
    runtime.limits=runtime.limits.model_copy(update={"cloud_max_model_requests":1})
    result=runtime.run([{"role":"user","content":"read"}],**run_arguments(app,project,policy))
    assert result.status==AgentRunStatus.COMPLETED
    assert len(model.requests)==2 and len(result.settled_calls)==1


def test_repeated_identical_calls_can_reach_model_completion(harness):
    make,app,project,state,policy=harness
    reads=[call("filesystem.read_text",{"path":str(project/"answer.txt")},"read-"+str(i)) for i in range(3)]
    service,runtime,model=make([*reads, ModelResponse.text("Done")])
    result=runtime.run([{"role":"user","content":"read"}],**run_arguments(app,project,policy))
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 4
    assert result.capability_calls == 3 and all(item.result.success for item in result.settled_calls)


def test_failed_child_receipt_keeps_write_evidence_and_notifies_history(harness):
    make,app,project,state,policy=harness
    service,runtime,model=make([call("filesystem.write_text",{"path":str(project/"answer.txt"),"text":"written"})])
    store=RunStore()
    def fail_settle(*args):raise RunStateUnavailable("The tool receipt could not be saved.")
    store.settle_tool=fail_settle
    runtime._run_store_factory=lambda _:store
    observed=[]
    result=runtime.run([{"role":"user","content":"write"}],**run_arguments(app,project,policy),settled_observer=observed.append)
    assert result.status==AgentRunStatus.INTERNAL_FAILURE
    assert len(observed)==len(result.settled_calls)==1 and len(model.requests)==1
    assert (project/"answer.txt").read_text()=="written"
    assert store.record.result==result


def test_local_provider_ids_are_scoped_to_response_not_global_to_run(harness):
    make,app,project,state,policy=harness
    path=project/"answer.txt"
    # Local adapters may number calls from zero for each response.
    service,runtime,model=make([call("filesystem.read_text",{"path":str(path)},"call_0"),
        call("filesystem.write_text",{"path":str(path),"text":"after"},"call_0"),ModelResponse.text("done")])
    model.mode="local"
    assert service.run("finish this project please\n"+str(project))=="done"
    assert path.read_text()=="after" and len(model.requests)==3
    settled=service._turn_result.settled_calls
    assert len({item.provider_message_id for item in settled})==2
    assert len({item.result.call_id for item in settled})==2
