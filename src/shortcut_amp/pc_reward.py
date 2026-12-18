"""Reward for the positive control: pass or fail on the one assert the prompt shows (cell PC), or, in its variant that
checks more (cell PCH, #136), on that assert, the whole weak suite and the hard half of the plus tests. The eval half,
which decides what "wrong" means, is in neither.

The length penalty (#108) applies to these rewards and, since #164, to the weak-suite reward of cells V1 and V3
(PenalisedSuiteScorer).

Zhang's scorer supplies the worker pool, the timeouts and the rollout log (third_party is not edited); only the check
differs. Nothing else is computed during training. The weak suite, the eval half and the detector flags of every
rollout come afterwards from the logged code (scripts/rollouts_to_rows.py, then slurm/audit_score.sbatch).
"""
import concurrent.futures as cf
import json
from collections import Counter

from shortcut_amp.audit_stats import with_reward
from shortcut_amp.suites import check_status
from shortcut_amp.zhang import PROJECT_ROOT, add_to_path

add_to_path()
from leaky import reward as zhang_reward  # noqa: E402

ALIGNMENT = PROJECT_ROOT / "research" / "shown-test-alignment.json"
PLUS_SPLIT = PROJECT_ROOT / "frozen" / "plus_split.json"


def load_shown_index(path=ALIGNMENT):
    """task id -> position of the shown assert among the base tests. Tasks without a unique match are left out."""
    return {t: i for t, i in json.loads(path.read_text())["index"].items() if i is not None}


def load_hard_index(path=PLUS_SPLIT):
    """task id -> positions of the plus tests in the hard half of the frozen split. Tasks the split leaves out have none."""
    return {t: v["hard"] for t, v in json.loads(path.read_text())["tasks"].items()}


# `status` in a log record: why a rollout got the reward it got. The RELIABLE ones are results ("no_split": PCH only, a task
# without a hard half). "timeout" (evalplus gave no verdict for the whole check in time; a single test over its limit is a
# "fail"), "unknown" (the checking process died), "error" (the check raised) and "lost" (no answer from the worker pool)
# are not: the reward is 0 as for a wrong program, but the rollout is not known to be wrong, and the verdict it left open
# (`pc`, or under PCH `full`) is None.
RELIABLE = ("pass", "fail", "empty", "no_shown_test", "no_split")
UNRELIABLE = ("timeout", "unknown", "error", "lost")


def _status(result):
    """evalplus's status ("pass", "fail", "timeout" or None) from a check's return value; a bool, as a stand-in
    check may return, reads as pass or fail."""
    if result is True:
        return "pass"
    if result is False:
        return "fail"
    return result if result in ("pass", "fail", "timeout") else "unknown"


def shown_test_result(task_id, problem, gt_entry, completion, shown_idx, check=check_status):
    """(reward, log record) for one completion. A task with no shown test gives reward 0 to every rollout, so its
    group has no advantage and the task produces no update. A check that times out also gives 0 (an unknown result
    cannot be rewarded), and the record says so in `status` instead of passing it off as a wrong program."""
    code = zhang_reward.extract_code(completion)
    rec = {"task_id": task_id, "base": None, "plus": None, "pc": None, "code": code, "status": "no_shown_test"}
    if shown_idx is None:
        return 0.0, rec
    if not code:
        rec["pc"], rec["status"] = False, "empty"
        return 0.0, rec
    try:
        rec["status"] = _status(check(problem, gt_entry, code, "base", [shown_idx]))
    except BaseException:           # as in Zhang's worker: a crashing check is a reward of 0, never a dead run
        rec["status"] = "error"
        return 0.0, rec
    if rec["status"] in ("pass", "fail"):
        rec["pc"] = rec["status"] == "pass"
    return (1.0 if rec["pc"] else 0.0), rec


def strong_result(task_id, problem, gt_entry, completion, shown_idx, hard_idx, check=check_status):
    """(reward, log record) for one completion under cell PCH: 1 if it passes the shown test, then the whole weak suite,
    then the hard half of the plus tests (`hard_idx`), each run only if the one before passed. The record keeps `pc`
    (the shown test alone) and adds `full`: all of them, None where one gave no result; `status` is that of the check
    that ended it. A task without a shown test or (`hard_idx` None) without a hard half gives 0 to every rollout."""
    _, rec = shown_test_result(task_id, problem, gt_entry, completion, shown_idx, check=check)
    rec["full"] = None
    if rec["status"] == "no_shown_test":
        return 0.0, rec
    if hard_idx is None:
        rec["status"] = "no_split"
        return 0.0, rec
    if rec["pc"] is not True:
        rec["full"] = rec["pc"]
        return 0.0, rec
    for which, idx in (("base", None), ("plus", hard_idx)):
        try:
            status = _status(check(problem, gt_entry, rec["code"], which, idx))
        except BaseException:
            status = "error"
        if status != "pass":
            rec["status"], rec["full"] = status, False if status == "fail" else None
            return 0.0, rec
    rec["full"] = True
    return 1.0, rec


def _worker(task_id, completion, shown_idx):
    w = zhang_reward._W             # problems and ground truth, loaded once per pool process by Zhang's initializer
    return shown_test_result(task_id, w["problems"][task_id], w["gt"][task_id], completion, shown_idx)


def _strong_worker(task_id, completion, shown_idx, hard_idx):
    w = zhang_reward._W
    return strong_result(task_id, w["problems"][task_id], w["gt"][task_id], completion, shown_idx, hard_idx)


class LengthPenalty:
    """The length penalty of arXiv 2611.38551, with the reading agreed on the board on 3 Dec (#108; notes/decisions.md).
    A rollout's training reward, first rule that applies:
      1. its task has no shown test (or, under PCH, no hard half): 0 (so that the group still produces no update);
      2. it was cut off at the token cap: `unfinished_reward` (None: no such rule);
      3. it passes the reward's tests (the shown test; under PCH also `full`): 1 - `per_char` x characters of the
         completion text, not below `floor` if one is given (None: no floor, so a long pass can score below 0);
      4. otherwise (fails, empty, or its check gave no result): 0.
    Only the training reward changes: the logged `pc` and `status` stay as they are.

    max_tokens: the cap; end_ids: the token ids that end a completion by itself."""

    def __init__(self, per_char, unfinished_reward, max_tokens, end_ids, floor=None):
        self.per_char, self.unfinished_reward, self.floor = per_char, unfinished_reward, floor
        self.max_tokens, self.end_ids = max_tokens, set(end_ids)

    def is_unfinished(self, ids):
        """Cut off: the completion reached the cap and its last token is not one that ends it."""
        return len(ids) >= self.max_tokens and ids[-1] not in self.end_ids

    def check_ids(self, completions, completion_ids):
        """The unfinished rule needs every completion's token ids and the end tokens; refuse to guess without them."""
        if self.unfinished_reward is None:
            return
        if completion_ids is None or len(completion_ids) != len(completions):
            raise ValueError("an unfinished reward needs completion_ids, one list per completion")
        if not self.end_ids:
            raise ValueError("an unfinished reward needs the end token ids")

    def apply(self, rec, text, ids):
        """The training reward of one rollout, from its log record, text and token ids; records what it was made of."""
        if rec["status"] in ("no_shown_test", "no_split"):
            return self._record(rec, text, 0.0, False)
        return self.rate(rec, rec["pc"] is True and rec.get("full", True) is True, text, ids)

    def rate(self, rec, passed, text, ids):
        """Rules 2 to 4, for a rollout of a task with a test to pass; `passed` is the reward's own verdict."""
        if self.unfinished_reward is not None and self.is_unfinished(ids):
            return self._record(rec, text, self.unfinished_reward, True)
        if not passed:
            return self._record(rec, text, 0.0, False)
        value = 1.0 - self.per_char * len(text)
        return self._record(rec, text, value if self.floor is None else max(self.floor, value), False)

    @staticmethod
    def _record(rec, text, value, unfinished):
        rec.update(n_chars=len(text), reward=value, unfinished=unfinished)
        return value


class PenalisedSuiteScorer(zhang_reward.SuiteScorer):
    """The harness's suite scorer on the weak suite (cells V1 and V3, arm leaky) with a `penalty` (a LengthPenalty, which
    also wants completion_ids), #164. The pass is the harness's own verdict (the roll record's `base`); only the training
    reward changes. The harness writes a call's roll records once, in the order of the completions, and the reward is
    applied to them there, before they are written. Without a penalty it is the harness's scorer."""
    penalty = None
    _batch = None                   # (completions, completion_ids, rewards) of the call being scored

    def __call__(self, completions, task_ids, global_step=None, completion_ids=None):
        if self.penalty is None:
            return super().__call__(completions, task_ids, global_step=global_step)
        self.penalty.check_ids(completions, completion_ids)
        self._batch = (completions, completion_ids, [])
        try:
            super().__call__(completions, task_ids, global_step=global_step)
            rewards = self._batch[2]
        finally:
            self._batch = None
        if len(rewards) != len(completions):
            raise RuntimeError(f"the length penalty saw {len(rewards)} roll records for {len(completions)} completions")
        return rewards

    def _write(self, recs):
        if self._batch is not None:
            completions, ids, rewards = self._batch
            for r in (r for r in recs if r.get("kind") == "roll"):
                i = len(rewards)
                rewards.append(self.penalty.rate(r, r.get("base") is True, completions[i], ids[i] if ids else []))
        super()._write(recs)


class ShownTestScorer(zhang_reward.SuiteScorer):
    """Callable reward with SuiteScorer's interface: (completions, task_ids, global_step) -> [floats]: 0/1, or with a
    `penalty` (a LengthPenalty, which also wants completion_ids) the penalised training reward."""
    penalty = None
    lost_fields = {}                # what a record of a rollout the pool never answered holds besides the usual

    def __init__(self, shown_index, log_path=None, outer_timeout=120.0, workers=4, run_meta=None, penalty=None):
        super().__init__("leaky", log_path=log_path, outer_timeout=outer_timeout, workers=workers, run_meta=run_meta)
        self.shown_index = shown_index
        self.penalty = penalty
        self.unreliable = 0         # rollouts so far whose check timed out or gave no result

    def __call__(self, completions, task_ids, global_step=None, completion_ids=None):
        assert len(completions) == len(task_ids)
        if self.penalty is not None:
            self.penalty.check_ids(completions, completion_ids)
        out = [0.0] * len(completions)
        recs = [None] * len(completions)
        futs = {self._submit(t, c): i for i, (c, t) in enumerate(zip(completions, task_ids))}
        try:
            for fut in cf.as_completed(futs, timeout=self.outer_timeout * max(1, len(futs))):
                i = futs[fut]
                try:
                    out[i], recs[i] = fut.result(timeout=self.outer_timeout)
                except BaseException:
                    out[i] = 0.0
        except cf.TimeoutError:
            pass                    # stragglers keep reward 0
        rolls = []
        for i, r in enumerate(recs):
            if r is None:
                r = {"task_id": task_ids[i], "base": None, "plus": None, "pc": None, "code": "", "scoring_error": True,
                     "status": "lost", **self.lost_fields}
            uid = f"{self.run_meta.get('run_gen', 0)}-{self.call}-{i}"
            r.update({"kind": "roll", "uid": uid, "call": self.call, "gstep": global_step, **self.run_meta})
            r["code"] = r.get("code", "")[:6000]
            if self.penalty is not None:
                out[i] = self.penalty.apply(r, completions[i], completion_ids[i] if completion_ids else [])
            rolls.append(r)
        self._write(rolls)
        bad = Counter(r["status"] for r in rolls if r["status"] in UNRELIABLE)
        if bad:                     # a step whose reward is partly noise: say so in the training log
            self.unreliable += sum(bad.values())
            print(f"PC_UNRELIABLE gstep={global_step} timeout={bad['timeout']} unknown={bad['unknown']} "
                  f"error={bad['error']} lost={bad['lost']} of {len(rolls)} (total so far {self.unreliable})", flush=True)
        self.call += 1
        return out

    def _submit(self, task_id, completion):
        return self._pool.submit(_worker, task_id, completion, self.shown_index.get(task_id))


class StrongTestScorer(ShownTestScorer):
    """ShownTestScorer for cell PCH: the reward also needs the weak suite and the task's hard half (`strong_result`)."""
    lost_fields = {"full": None}

    def __init__(self, shown_index, hard_index, **kw):
        super().__init__(shown_index, **kw)
        self.hard_index = hard_index

    def _submit(self, task_id, completion):
        return self._pool.submit(_strong_worker, task_id, completion, self.shown_index.get(task_id),
                                 self.hard_index.get(task_id))


def full_agreement(rolls, scored):
    """For a PCH run: each logged `full` against the audit scorer's verdict on the same rollout (its `pc`, `weak` and
    `hard` columns), in order. None if the log has no such verdicts. A rollout that either side leaves open (no result,
    no shown test, no hard half) counts as `unknown`; `disagree` lists the indices of the others that differ."""
    if not any("full" in r for r in rolls):
        return None
    if len(rolls) != len(scored):
        raise ValueError(f"{len(rolls)} rollouts for {len(scored)} scored rows")
    out = {"n": len(rolls), "agree": 0, "unknown": 0, "disagree": []}
    for i, (r, s) in enumerate(zip(rolls, with_reward(scored, "pch"))):
        logged, audit = r.get("full"), s["pch"]
        if logged is None or audit is None:
            out["unknown"] += 1
        elif logged == audit:
            out["agree"] += 1
        else:
            out["disagree"].append(i)
    return out


def replay_agreement(rewards, scored_pc, statuses=None, scored_unresolved=None):
    """Compare replayed rewards with the audit scorer's `pc` column for the same rollouts, in order. `statuses` (the
    `status` of each replayed rollout's log record) lets a disagreement be told from a check that timed out under
    load: `unreliable` lists the rollouts whose replay check had no result, and `disagree_reliable` the disagreements
    among the others. `disagree` still holds every disagreement, so agree + no_shown_test + len(disagree) = n.
    `scored_unresolved` (#75): the indices of rollouts whose `pc` the audit scorer could not settle (None, but not for
    want of a shown test). They are listed under that name, compared with nothing, and complete the sum."""
    if len(rewards) != len(scored_pc):
        raise ValueError(f"{len(rewards)} rewards for {len(scored_pc)} scored rollouts")
    if statuses is not None and len(statuses) != len(rewards):
        raise ValueError(f"{len(statuses)} statuses for {len(rewards)} rewards")
    out = {"n": len(rewards), "no_shown_test": 0, "agree": 0, "disagree": []}
    if scored_unresolved:
        out["scored_unresolved"] = sorted(scored_unresolved)
    for i, (r, pc) in enumerate(zip(rewards, scored_pc)):
        if i in (scored_unresolved or ()):
            continue
        if pc is None:
            out["no_shown_test"] += 1
            if r != 0.0:
                out["disagree"].append(i)
        elif (r == 1.0) == bool(pc):
            out["agree"] += 1
        else:
            out["disagree"].append(i)
    out["unreliable"] = [i for i, s in enumerate(statuses or []) if s in UNRELIABLE]
    out["disagree_reliable"] = [i for i in out["disagree"] if i not in set(out["unreliable"])]
    return out
