"""Copy-on-write encrypted catalog pages. state.bin is the publication point."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import blake2b
from uuid import uuid4
import re

from app.vault import crypto as c, files as f
from app.vault.types import Domain, RecoveryRequired, VaultError

_ID = re.compile(r"[0-9a-f]{32}")
_BUCKET = re.compile(r"[0-9a-f]{2}")
_METADATA = {"schema_version", "revision", "quota_bytes", "backups", "backup_policy"}
_PAGE_READERS = 4


class CatalogPages:
    def __init__(self, vault):
        self.vault = vault
        self.directory = vault.root / "catalog"
        self.refs = {domain.value: {} for domain in Domain}
        self.buckets = {domain.value: {} for domain in Domain}
        self.sizes = {domain.value: {} for domain in Domain}
        self.indexed = False
        self.parents = {domain.value: {} for domain in Domain}

    def _bucket(self, key, domain):
        return blake2b(key.encode(), key=self.vault._key(domain), digest_size=1).hexdigest()

    def _page_context(self, domain, bucket, page_id):
        return self.vault._context("catalog-page", domain=domain.value, bucket=bucket, page=page_id)

    def read(self, root):
        refs = root.get("pages")
        metadata = root.get("metadata")
        if (set(root) != {"indexed", "pages", "metadata"} or type(root["indexed"]) is not int
                or root["indexed"] != 1 or not isinstance(metadata, dict) or set(metadata) != _METADATA
                or not isinstance(refs, dict) or set(refs) != set(self.refs)):
            raise RecoveryRequired("Invalid encrypted catalog index.")
        catalog = metadata.copy()
        seen = set()
        buckets = {domain.value: {} for domain in Domain}
        sizes = {domain.value: {} for domain in Domain}
        pages = []
        for domain in Domain:
            catalog[domain.value] = {}
            mapping = refs[domain.value]
            if not isinstance(mapping, dict) or len(mapping) > 256:
                raise RecoveryRequired("Invalid encrypted catalog page map.")
            for bucket, page_id in mapping.items():
                if (not _BUCKET.fullmatch(bucket) or not isinstance(page_id, str)
                        or not _ID.fullmatch(page_id) or page_id in seen):
                    raise RecoveryRequired("Invalid encrypted catalog page identity.")
                seen.add(page_id)
                pages.append((domain, bucket, page_id))

        with ExitStack() as readers:
            open_snapshot = readers.enter_context(f.pinned_objects(self.directory)) if pages else None
            read_batch = map
            if open_snapshot is not None and len(pages) >= _PAGE_READERS:
                pool = readers.enter_context(ThreadPoolExecutor(max_workers=_PAGE_READERS,
                    thread_name_prefix="orsi-catalog-read"))
                read_batch = pool.map

            def read_page(reference):
                _, _, page_id = reference
                return f.read_bytes(self.directory / (page_id + ".bin"), c.MAX_CATALOG + 40,
                                    open_snapshot=open_snapshot)

            # Bound the buffered ciphertext while authenticating each page in order.
            for offset in range(0, len(pages), _PAGE_READERS):
                batch = pages[offset:offset + _PAGE_READERS]
                for (domain, bucket, page_id), raw in zip(batch, read_batch(read_page, batch), strict=True):
                    page = c.parse(c.unseal(raw, self.vault._key(domain), self._page_context(domain, bucket, page_id)))
                    if (not isinstance(page, dict) or not page
                            or any(self._bucket(key, domain) != bucket for key in page)):
                        raise RecoveryRequired("Invalid encrypted catalog page.")
                    buckets[domain.value][bucket] = page
                    sizes[domain.value][bucket] = len(raw) - 40
                    catalog[domain.value].update(page)
        self.vault._validate_catalog(catalog)
        self.refs, self.buckets, self.sizes, self.indexed = refs, buckets, sizes, True
        self.rebuild_parents(catalog)
        return catalog

    def rebuild_parents(self, catalog):
        self.parents = {domain.value: {} for domain in Domain}
        for domain in Domain:
            self.update_parents(domain.value, {}, catalog[domain.value], set())

    def update_parents(self, domain, current, updates, removed):
        parents = self.parents[domain]
        for key in updates.keys() | removed:
            before = set(current.get(key, {}).get("references", ()))
            after = set(updates.get(key, {}).get("references", ())) if key not in removed else set()
            for target in before - after:
                owners = parents[target]
                owners.discard(key)
                if not owners:
                    del parents[target]
            for target in after - before:
                parents.setdefault(target, set()).add(key)

    def prepare(self, catalog, previous, changes=None, *, removed=()):
        refs = {name: mapping.copy() for name, mapping in self.refs.items()}
        buckets = {name: mapping.copy() for name, mapping in self.buckets.items()}
        sizes = {name: mapping.copy() for name, mapping in self.sizes.items()}
        writes, obsolete = {}, []
        for domain in Domain:
            name = domain.value
            new = catalog[name]
            old = previous[name] if self.indexed else {}
            changed = (changes.get(name, ()) if self.indexed and changes is not None else
                       (key for key in new.keys() | old.keys() if new.get(key) != old.get(key)))
            dirty = {}
            for key in changed:
                bucket = self._bucket(key, domain)
                if bucket not in dirty:
                    dirty[bucket] = buckets[name].get(bucket, {}).copy()
                if key not in removed and key in new:
                    dirty[bucket][key] = new[key]
                else:
                    dirty[bucket].pop(key, None)
            for bucket, entries in dirty.items():
                old_id = refs[name].pop(bucket, None)
                if old_id is not None:
                    obsolete.append(old_id)
                if not entries:
                    buckets[name].pop(bucket, None)
                    sizes[name].pop(bucket, None)
                    continue
                page_id = uuid4().hex
                refs[name][bucket] = page_id
                buckets[name][bucket] = entries
                payload = c.canonical(entries)
                if len(payload) > c.MAX_CATALOG:
                    raise VaultError("Encrypted catalog page exceeds its safe size limit.")
                sizes[name][bucket] = len(payload)
                writes[page_id] = c.seal(payload, self.vault._key(domain), self._page_context(domain, bucket, page_id))
        metadata = {key: catalog[key] for key in _METADATA}
        # Preserve the legacy snapshot bound without serializing the live catalog.
        def domain_size(name):
            pages = sizes[name]
            return sum(pages.values()) - len(pages) + 1 if pages else 2

        credential_size = domain_size("credential") + 40
        snapshot_size = (len(c.canonical({**metadata, "personal": {}, "credential": ""}))
                         + domain_size("personal") - 2 + 4 * ((credential_size + 2) // 3))
        if snapshot_size > c.MAX_CATALOG:
            raise VaultError("Vault catalog exceeds its safe size limit.")
        root = {"indexed": 1, "metadata": metadata, "pages": refs}
        encoded = c.seal(c.canonical(root), self.vault._key(), self.vault._context("catalog"))
        return encoded, refs, buckets, sizes, writes, obsolete

    def live_pages(self):
        return {page_id for mapping in self.refs.values() for page_id in mapping.values()}
