REMOTE ?= stanger
REMOTE_DIR ?= shortcut-amplification
# make sync refuses to run without the local harness: an agent worktree does not check out the submodule, and a
# --delete sync from one would otherwise empty the cluster's copy of it. third_party is also excluded, so --delete
# can never touch it. Stale files on the cluster are deleted only when a human types DELETE=1 (make sync DELETE=1; any other value, DELETE=0 too, does not delete);
# without it the sync only adds and updates, as scripts/cluster/sync.sh (which agents use) always does.
DELETE ?=
HARNESS ?= third_party/rlvr-leaky-suite/src

.PHONY: sync test-remote
sync:
	@test -d $(HARNESS) || { echo "make sync: $(HARNESS) is missing here (an agent worktree has no submodule checkout), so a --delete sync could empty the cluster's harness. Use scripts/cluster/sync.sh, which never deletes." >&2; exit 1; }
	@(git rev-parse HEAD; git status --porcelain --untracked-files=no | grep -q . && echo dirty || true) > .sync_commit
	rsync -az $(if $(filter 1,$(DELETE)),--delete) --exclude .git --exclude /third_party --exclude __pycache__ --exclude .pytest_cache \
	  --exclude /.superpowers --exclude /logs --exclude /runs ./ $(REMOTE):$(REMOTE_DIR)/

test-remote: sync
	ssh $(REMOTE) 'cd $(REMOTE_DIR) && source slurm/env.sh && pytest -m "not slow" -q'
