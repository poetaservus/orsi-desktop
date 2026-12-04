"""A failed exit confirmation retains authority until a verified retry."""
from types import SimpleNamespace

import pytest

from app.runtime.owned_process import OwnedProcess,ProcessOwnershipError


def test_failed_descendant_wait_keeps_release_armed_and_retry_verifies_exact_handles():
    class Api:
        settled=False
        def __init__(self):self.closed=[];self.waited=[];self.next_handle=300
        def QueryInformationJobObject(self,job,kind,output,size,returned):
            if kind==3:
                output._obj.assigned=output._obj.count=0 if self.settled else 1
                if not self.settled:output._obj.pids[0]=42
            else:output._obj.active=0
            return True
        def OpenProcess(self,*args):self.next_handle+=1;return self.next_handle
        def IsProcessInJob(self,process,job,output):output._obj.value=True;return True
        def TerminateJobObject(self,*args):return True
        def WaitForSingleObject(self,handle,timeout):
            self.waited.append(handle);return 0 if handle==202 or self.settled else 258
        def GetExitCodeProcess(self,handle,output):output._obj.value=1;return True
        def CloseHandle(self,handle):self.closed.append(handle);return True
    api=Api();process=OwnedProcess(api,101,SimpleNamespace(pid=42,process=202))
    try:
        with pytest.raises(ProcessOwnershipError,match='descendant exit'):process.close()
        assert process._release.alive and api.closed==[]
        with pytest.raises(ProcessOwnershipError,match='descendant exit'):process.close()
        assert process._release.alive and api.closed==[]
        api.settled=True;process.close()
        assert not process._release.alive
        assert sorted(api.closed)==[101,202,301,302]
        before=list(api.closed);process.close();assert api.closed==before
    finally:process._release._abandon()
