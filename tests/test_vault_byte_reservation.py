"""Whole-batch reservation for immutable sources, with fresh publication checks."""
from io import BytesIO

import pytest

from app.vault import crypto as c
from app.vault.engine import Vault
from app.vault.types import QuotaExceeded, RecordWrite, State, StorageUnavailable, VaultError


PASSWORD = b'synthetic-byte-reservation-test'


@pytest.fixture
def vault(tmp_path):
    value = Vault.create(tmp_path / 'profile', PASSWORD)
    yield value
    value.lock()


@pytest.mark.parametrize('count', [1, 2, 4, 10])
def test_immutable_batch_uses_two_fresh_workspace_inventories(vault, count):
    scans = []
    vault.external_usage = lambda: scans.append(True) or 0
    writes = tuple(RecordWrite(f'state/{i}', b'synthetic state') for i in range(count))
    vault.write_batch(writes)
    assert len(scans) == 2  # Reserve the entire batch, then recheck before publication.
    assert all(vault.read(write.path) == write.source for write in writes)


@pytest.mark.parametrize('size', [0, 1, c.CHUNK - 1, c.CHUNK, c.CHUNK + 1, c.CHUNK * 3 + 7])
def test_reserved_ciphertext_size_matches_actual_stream_format(vault, monkeypatch, size):
    payload = b'x' * size
    reserved = []
    original = c.write_object
    def measured(path, source, key, context, reserve):
        def record(amount):
            reserved.append(amount)
            reserve(amount)
        return original(path, source, key, context, record)
    monkeypatch.setattr(c, 'write_object', measured)
    vault.put('state/source', payload)
    entry = vault._catalog['personal']['state/source']
    ciphertext = vault.root / 'objects' / (entry['object_id'] + '.bin')
    assert c.object_storage_size(size) == sum(reserved) == ciphertext.stat().st_size
    assert vault.read('state/source') == payload


def test_workspace_growth_before_publication_rejects_whole_byte_batch(vault):
    vault.put('state/retained', b'original')
    committed = (vault.root / 'state.bin').read_bytes()
    scans = []
    def usage():
        scans.append(True)
        return 0 if len(scans) == 1 else vault.quota_bytes + 1
    vault.external_usage = usage
    with pytest.raises(QuotaExceeded):
        vault.write_batch((RecordWrite('state/one', b'one'), RecordWrite('state/two', b'two')))
    assert (vault.root / 'state.bin').read_bytes() == committed
    assert vault.list_paths() == ('state/retained',)
    vault.external_usage = lambda: 0
    vault.lock()
    vault.unlock(PASSWORD)
    assert vault.read('state/retained') == b'original'
    assert 'state/one' not in vault.list_paths() and 'state/two' not in vault.list_paths()


def test_next_byte_batch_never_reuses_previous_workspace_measurement(vault):
    usage = [0]
    vault.external_usage = lambda: usage[0]
    vault.put('state/retained', b'original')
    usage[0] = vault.quota_bytes + 1
    with pytest.raises(QuotaExceeded):
        vault.put('state/new', b'rejected')
    assert vault.read('state/retained') == b'original' and 'state/new' not in vault.list_paths()


def test_streams_recheck_growth_during_read_including_mixed_batches(vault):
    usage = [0]
    vault.external_usage = lambda: usage[0]
    class GrowingStream(BytesIO):
        def read(self, size=-1):
            usage[0] = vault.quota_bytes + 1
            return super().read(size)
    with pytest.raises(QuotaExceeded):
        vault.write_batch((RecordWrite('state/bytes', b'bytes'),
                           RecordWrite('state/stream', GrowingStream(b'x' * (2 * c.CHUNK)))))
    assert not vault.list_paths()


def test_disk_loss_during_byte_staging_never_publishes_catalog(vault, monkeypatch):
    import app.vault.engine as engine
    vault.put('state/retained', b'original')
    committed = (vault.root / 'state.bin').read_bytes()
    normal = engine.shutil.disk_usage(vault.root)
    checks = []
    def disk_usage(path):
        checks.append(True)
        return normal if len(checks) == 1 else normal._replace(free=0)
    monkeypatch.setattr(engine.shutil, 'disk_usage', disk_usage)
    with pytest.raises(StorageUnavailable):
        vault.put('state/new', b'rejected')
    assert vault.state == State.UNAVAILABLE
    assert (vault.root / 'state.bin').read_bytes() == committed
    vault.unlock(PASSWORD)
    assert vault.read('state/retained') == b'original'
    assert 'state/new' not in vault.list_paths()


def test_object_limit_rejects_known_bytes_before_staging(vault, monkeypatch):
    monkeypatch.setattr(c, 'MAX_OBJECT', 4)
    with pytest.raises(VaultError, match='object limit'):
        vault.put('state/oversized', b'12345')
    assert not vault.list_paths()


@pytest.mark.parametrize('difference', [-1, 1])
def test_ciphertext_bound_mismatch_cannot_publish_a_record(vault, monkeypatch, difference):
    committed = (vault.root / 'state.bin').read_bytes()
    bound = c.object_storage_size
    monkeypatch.setattr(c, 'object_storage_size', lambda size: bound(size) + difference)
    with pytest.raises(VaultError, match='reserved storage size'):
        vault.put('state/mismatch', b'synthetic state')
    assert (vault.root / 'state.bin').read_bytes() == committed
    assert not vault.list_paths()
