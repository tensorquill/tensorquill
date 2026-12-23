"""`tensorquill.sampler_info` and `tensorquill.tap_sampler`: how a training loop that draws its own batches has the order
its samples are drawn in recorded, through the public names the Hugging Face integration uses (build ticket 13 of the
framework-neutral work, Dec 19, 2026).

A tap observes a sampler or batch sampler in the order it yields and never changes what it yields: `pop_indices()` hands
the observed index batches out one at a time, to be passed to `session.data`; `skip_batches(count)` leaves a skipped
prefix out of what is observed; `close()` gives the sampler its own class back.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, RandomSampler, SequentialSampler

import tensorquill


class _Own:
    """A sampler of a training loop's own, which says whether it shuffles and its rank."""

    def __init__(self, order, shuffle=None, rank=None):
        self.order = list(order)
        if shuffle is not None:
            self.shuffle = shuffle
        if rank is not None:
            self.rank = rank

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


def test_sampler_info_reads_the_sampler_that_draws_its_shuffle_and_rank():
    data = list(range(8))
    distributed = DistributedSampler(data, num_replicas=2, rank=1, shuffle=False)
    assert tensorquill.sampler_info(DataLoader(data, sampler=distributed, batch_size=2)) == (distributed, False, 1)
    random = RandomSampler(data)
    assert tensorquill.sampler_info(DataLoader(data, sampler=random, batch_size=2)) == (random, True, None)
    sequential = DataLoader(data, batch_size=2)
    assert tensorquill.sampler_info(sequential) == (sequential.sampler, False, None)
    own = _Own(range(8), shuffle=True, rank=3)
    batches = BatchSampler(own, batch_size=2, drop_last=False)
    assert tensorquill.sampler_info(DataLoader(data, batch_sampler=batches)) == (own, True, 3)


def test_a_tap_hands_out_the_batches_drawn_in_yield_order_and_then_none():
    batches = BatchSampler(_Own([5, 2, 7, 1, 0]), batch_size=2, drop_last=False)
    tap = tensorquill.tap_sampler(batches)
    assert tap is not None
    assert tap.pop_indices() is None
    drawn = iter(batches)
    assert [next(drawn), next(drawn)] == [[5, 2], [7, 1]]
    assert tap.pop_indices() == [5, 2]
    assert next(drawn) == [0]
    assert [tap.pop_indices(), tap.pop_indices(), tap.pop_indices()] == [[7, 1], [0], None]
    tap.close()


class _Counted(_Own):
    """Counts the items its iterator has produced, so a tap that drew one more than was asked is seen."""

    produced = 0

    def __iter__(self):
        for item in self.order:
            _Counted.produced += 1
            yield item


def test_a_tap_draws_nothing_ahead_and_hands_out_prefetched_batches_across_steps_and_passes():
    _Counted.produced = 0
    sampler = _Counted([[0, 1], [2, 3], [4, 5], [6, 7]])
    tap = tensorquill.tap_sampler(sampler)
    drawn = iter(sampler)
    assert _Counted.produced == 0
    first_step = [next(drawn), next(drawn)]
    second_step = [next(drawn), next(drawn)]
    assert _Counted.produced == 4 and first_step + second_step == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert [tap.pop_indices() for _ in range(2)] == [[0, 1], [2, 3]]
    assert [tap.pop_indices() for _ in range(2)] == [[4, 5], [6, 7]]
    left = iter(sampler)
    assert next(left) == [0, 1]
    other = iter(sampler)
    assert next(other) == [0, 1]
    assert [tap.pop_indices(), tap.pop_indices()] == [[0, 1], None]
    tap.close()


def test_a_sampler_that_refuses_a_class_change_is_left_alone_and_yields():
    class Refusing(_Own):
        def __setattr__(self, name, value):
            if name == "__class__":
                raise TypeError("this sampler keeps its class")
            super().__setattr__(name, value)

    sampler = Refusing([3, 1, 2])
    assert tensorquill.tap_sampler(sampler) is None
    assert type(sampler) is Refusing and list(sampler) == [3, 1, 2]
    assert tensorquill.tap_sampler([[0, 1], [2]]) is None
    drawn = (batch for batch in [[0, 1], [2]])
    assert tensorquill.tap_sampler(drawn) is None
    assert list(drawn) == [[0, 1], [2]]


def test_a_sampler_that_forbids_subclasses_is_left_untapped():
    class Final(_Own):
        def __init_subclass__(cls):
            raise RuntimeError("cannot be subclassed")

    sampler = Final([2, 1])
    assert tensorquill.tap_sampler(sampler) is None
    assert type(sampler) is Final and list(sampler) == [2, 1]


def test_a_sampler_error_reaches_the_loop_as_it_was_raised_and_what_came_before_is_kept():
    failure = ValueError("the shard is gone")

    class Failing(_Own):
        def __iter__(self):
            yield [0, 1]
            raise failure

    sampler = Failing([])
    tap = tensorquill.tap_sampler(sampler)
    drawn = iter(sampler)
    assert next(drawn) == [0, 1]
    with pytest.raises(ValueError) as raised:
        next(drawn)
    assert raised.value is failure
    assert [tap.pop_indices(), tap.pop_indices()] == [[0, 1], None]
    tap.close()


def test_a_pass_that_overflows_its_queue_hands_out_none_until_the_next_pass(monkeypatch):
    from tensorquill import data

    monkeypatch.setattr(data, "_FIFO_LIMIT", 3)
    sampler = _Own([[0], [1], [2], [3], [4]])
    tap = tensorquill.tap_sampler(sampler)
    assert list(sampler) == [[0], [1], [2], [3], [4]]
    assert tap.pop_indices() is None
    drawn = iter(sampler)
    assert next(drawn) == [0]
    assert [tap.pop_indices(), tap.pop_indices()] == [[0], None]
    tap.close()


def test_a_skip_set_before_the_pass_leaves_the_prefix_out_once_and_the_sampler_yields_all():
    sampler = _Own([[0], [1], [2], [3], [4]])
    tap = tensorquill.tap_sampler(sampler)
    tap.skip_batches(2)
    assert list(sampler) == [[0], [1], [2], [3], [4]]
    assert [tap.pop_indices() for _ in range(4)] == [[2], [3], [4], None]
    drawn = iter(sampler)
    assert next(drawn) == [0]
    assert tap.pop_indices() == [0]
    tap.close()


def test_a_skip_set_after_prefetch_began_drops_the_queued_prefix_once():
    sampler = _Own([[0], [1], [2], [3], [4]])
    tap = tensorquill.tap_sampler(sampler)
    drawn = iter(sampler)
    assert next(drawn) == [0]
    tap.skip_batches(2)
    assert tap.pop_indices() is None
    assert [next(drawn), next(drawn)] == [[1], [2]]
    assert [tap.pop_indices(), tap.pop_indices()] == [[2], None]
    assert list(drawn) == [[3], [4]]
    assert [tap.pop_indices(), tap.pop_indices(), tap.pop_indices()] == [[3], [4], None]
    again = iter(sampler)
    assert next(again) == [0]
    assert tap.pop_indices() == [0]
    tap.close()


def test_a_later_skip_replaces_one_not_applied_and_zero_cancels_it():
    sampler = _Own([[0], [1], [2]])
    tap = tensorquill.tap_sampler(sampler)
    tap.skip_batches(2)
    tap.skip_batches(1)
    assert list(sampler) == [[0], [1], [2]]
    assert [tap.pop_indices(), tap.pop_indices()] == [[1], [2]]
    tap.skip_batches(2)
    tap.skip_batches(0)
    assert list(sampler) == [[0], [1], [2]]
    assert tap.pop_indices() == [0]
    tap.close()


class _Positional(torch.utils.data.Sampler):
    def __new__(cls, n):
        obj = super().__new__(cls)
        obj.n = n
        return obj

    def __init__(self, n):
        self.offset = 0

    def __getnewargs__(self):
        return (self.n,)

    def __iter__(self):
        return iter(range(self.offset, self.offset + self.n))


class _Keyword(_Positional):
    def __new__(cls, *, n):
        return super().__new__(cls, n)

    def __getnewargs_ex__(self):
        return (), {"n": self.n}


@pytest.mark.parametrize("cls", [_Positional, _Keyword])
def test_a_tap_preserves_sampler_constructor_arguments_during_a_pass(cls):
    import copy
    import pickle

    sampler = cls(n=3)
    sampler.offset = 7
    tap = tensorquill.tap_sampler(sampler)
    it = iter(sampler)
    assert next(it) == 7
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        clone = pickle.loads(pickle.dumps(sampler, protocol))
        assert type(clone) is cls and list(clone) == [7, 8, 9]
    for clone in (copy.copy(sampler), copy.deepcopy(sampler)):
        assert type(clone) is cls and vars(clone) == vars(sampler)
    assert list(it) == [8, 9]
    assert [tap.pop_indices() for _ in range(4)] == [7, 8, 9, None]
    tap.close()
    assert type(sampler) is cls


def test_a_tapped_sampler_pickles_and_copies_as_its_own_class_and_close_gives_its_class_back():
    """A tapped sampler pickles (every protocol) and copies as its own, untapped class with its state, and the tapped
    one goes on recording. Pickling raised PicklingError at cb90e4a5 (proof13/base_tap_copy_check.py)."""
    import copy
    import pickle

    sampler = DistributedSampler(list(range(8)), num_replicas=2, rank=1, shuffle=True, seed=3)
    sampler.set_epoch(2)
    want = list(sampler)
    tap = tensorquill.tap_sampler(sampler)
    assert type(sampler) is not DistributedSampler and isinstance(sampler, DistributedSampler)
    assert type(sampler).__name__ == "DistributedSampler" and type(sampler).__qualname__ == "DistributedSampler"
    clones = [pickle.loads(pickle.dumps(sampler, protocol)) for protocol in range(pickle.HIGHEST_PROTOCOL + 1)]
    for clone in (*clones, copy.copy(sampler), copy.deepcopy(sampler)):
        assert type(clone) is DistributedSampler and clone.epoch == 2 and list(clone) == want
        assert vars(clone) == vars(sampler)
    assert tap.pop_indices() is None
    batches = BatchSampler(_Own([4, 0, 3]), batch_size=2, drop_last=False)
    batch_tap = tensorquill.tap_sampler(batches)
    clone = pickle.loads(pickle.dumps(batches))
    assert type(clone) is BatchSampler and list(clone) == [[4, 0], [3]] and batch_tap.pop_indices() is None
    assert list(batches) == [[4, 0], [3]] and batch_tap.pop_indices() == [4, 0]
    batch_tap.close()
    assert list(sampler) == want and sampler.epoch == 2
    assert tap.pop_indices() == want[0]
    tap.close()
    assert type(sampler) is DistributedSampler
    tap.close()
    assert type(sampler) is DistributedSampler and list(sampler) == want


def test_two_samplers_of_one_class_keep_their_own_queues_and_skips_and_one_closes_alone():
    first = BatchSampler(_Own(range(6)), batch_size=2, drop_last=False)
    second = BatchSampler(_Own(range(10, 16)), batch_size=3, drop_last=False)
    tap_first, tap_second = tensorquill.tap_sampler(first), tensorquill.tap_sampler(second)
    tap_second.skip_batches(1)
    a, b = iter(first), iter(second)
    assert [next(a), next(b), next(a), next(b)] == [[0, 1], [10, 11, 12], [2, 3], [13, 14, 15]]
    assert [tap_first.pop_indices(), tap_second.pop_indices()] == [[0, 1], [13, 14, 15]]
    tap_first.close()
    tap_first.close()
    assert type(first) is BatchSampler and type(second) is not BatchSampler
    assert next(a) == [4, 5]
    assert [tap_first.pop_indices(), tap_first.pop_indices()] == [[2, 3], None]
    again = iter(second)
    assert next(again) == [10, 11, 12]
    assert [tap_second.pop_indices(), tap_second.pop_indices()] == [[10, 11, 12], None]
    assert list(iter(first)) == [[0, 1], [2, 3], [4, 5]] and tap_first.pop_indices() is None
    tap_second.close()
    assert type(second) is BatchSampler


class _OnceBatch(BatchSampler):
    """Gives each batch's indices as an iterator, which can be read once."""

    def __iter__(self):
        for indices in super().__iter__():
            yield iter(indices)


@pytest.mark.parametrize("tapped", [False, True], ids=["watch_loader", "tap_sampler"])
@pytest.mark.parametrize(("sampler", "known", "units"), [
    (BatchSampler, 2, "matched"),
    (_OnceBatch, None, "unavailable"),
], ids=["lists", "iterators"])
def test_indices_the_loader_has_used_up_are_unknown_and_never_counted_as_zero(sampler, known, units, tapped):
    """PyTorch's map-style fetcher reads a batch's indices to make the batch, so an iterator of them is empty once the
    loop has the batch. How many it held is then unknown, and so are the rows of a batch of text, which has no shape.
    Nothing reads the iterator before the loader does or puts another in its place: the batches are the same."""
    sink = tensorquill.MemorySink()
    session = tensorquill.init(torch.nn.Linear(2, 1), sink=sink, auto_step=False, batch_plan={"rows": 2},
                               heartbeat_seconds=None, stack_seconds=None)
    loader, batches = DataLoader(list("abcd"), batch_sampler=sampler(range(4), 2, False)), []
    if tapped:
        tap, passed = tensorquill.tap_sampler(loader.batch_sampler), session.loader_pass(loader)
        for index, batch in enumerate(loader):
            passed.data(tap.pop_indices(), inputs=batch, batch_index=index)
            batches.append(batch)
            session.step()
        passed.exhausted()
        tap.close()
    else:
        for batch in session.watch_loader(loader):
            batches.append(batch)
            session.step()
    session.close()
    assert batches == [["a", "b"], ["c", "d"]]
    group = {"pass": "loader:1", "n": 1, "rows": known, "examples": None, "indices": known}
    assert [record["batch_units"]["groups"] for record in sink.records] == [[group], [{**group, "end": True}]]
    hashes = [tensorquill.batch_hash([0, 1]), tensorquill.batch_hash([2, 3])] if known else [None, None]
    assert [record["data"].get("batch_hash") for record in sink.records] == hashes
    assert tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]["units"]["state"] == units


class _Indexed(torch.utils.data.Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return {"x": torch.tensor([float(index), 0.0, 0.0, 0.0]), "labels": torch.tensor(0.0)}


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Linear(4, 1)

    def forward(self, x, labels=None):
        return {"loss": (self.net(x).squeeze(-1) - labels).pow(2).mean()}


class _Passes:
    """A training loop's own sampler: a fixed order for each epoch, said to shuffle, with an epoch of its own that it
    moves on by one when a pass ends, as Accelerate's SeedableRandomSampler does."""

    shuffle = True

    def __init__(self, orders):
        self.orders, self.epoch = orders, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        yield from self.orders[self.epoch]
        self.epoch += 1

    def __len__(self):
        return len(self.orders[0])


def test_a_plain_loop_with_a_sampler_of_its_own_records_the_data_fields_the_trainer_records(tmp_path):
    """The Trainer draws two shuffled passes of 8 samples in batches of 2 and accumulates 2 batches a step. A plain loop
    whose own sampler draws the same order, tapped with `tap_sampler` and read with `sampler_info`, records the same
    `data` for every step, sampler epoch included: the epoch the sampler drew the pass with, read by the plain loop
    before the pass begins. At cb90e4a5 the Trainer recorded [0, 1, 1, 2]: Accelerate's sampler moves its epoch on when
    its pass ends, and the Trainer's loader reads a batch ahead, so the last fetch of a pass read the next epoch."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from tensorquill.data import dataset_info
    from tensorquill.integrations.huggingface import TensorQuillCallback

    dataset = _Indexed()
    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), num_train_epochs=2, per_device_train_batch_size=2, gradient_accumulation_steps=2,
        report_to="none", save_strategy="no", disable_tqdm=True, use_cpu=True, seed=42, learning_rate=0.01)
    trainer = transformers.Trainer(model=_Model(), args=args, train_dataset=dataset,
                                   callbacks=[TensorQuillCallback(sink=sink, batch_refs=True, run_id="trainer")])
    trainer.train()
    from_trainer = [record["data"] for record in sink.records]
    drawn = [mb["ref"]["indices"] for data in from_trainer for mb in data["microbatches"]]
    assert len(from_trainer) == 4 and len(drawn) == 8 and sorted(sum(drawn[:4], [])) == list(range(8))

    model = _Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    sampler = _Passes([sum(drawn[:4], []), sum(drawn[4:], [])])
    loader = DataLoader(dataset, sampler=sampler, batch_size=2)
    plain = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=plain, run_id="plain", heartbeat_seconds=None, stack_seconds=None)
    tap = tensorquill.tap_sampler(loader.batch_sampler)
    assert tap is not None
    own, shuffle, rank = tensorquill.sampler_info(loader)
    assert own is sampler
    try:
        for epoch in range(2):
            own.set_epoch(epoch)
            drawn_with = own.epoch
            for index, batch in enumerate(loader):
                session.data(tap.pop_indices(), epoch=epoch, sampler_epoch=drawn_with,
                             shuffle=shuffle, data_rank=rank, batch_ref=True, batch_index=index,
                             dataset=dataset_info(dataset))
                model(**batch)["loss"].backward()
                if index % 2 == 1:
                    optimizer.step()
                    optimizer.zero_grad()
    finally:
        tap.close()
        session.close()
    from_plain = [record["data"] for record in plain.records]
    assert [data["sampler_epoch"] for data in from_trainer] == [0, 0, 1, 1]
    assert from_plain == from_trainer


def test_a_reused_iterator_and_an_unreadable_epoch_do_not_reuse_the_previous_sampler_epoch():
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    class Sampler:
        current = 1

        @property
        def epoch(self):
            if self.current is None:
                raise RuntimeError("epoch unavailable")
            return self.current

    class Trainer:
        def get_batch_samples(self, iterator, count):
            sampler.current = 99
            return [next(iterator)], None

        def training_step(self, model, inputs):
            pass

        def train(self, callback):
            model, state = _Model(), transformers.TrainerState()
            callback.on_train_begin(None, state, None, model=model, train_dataloader=SimpleNamespace(sampler=sampler))
            same = iter([1, 2])
            for epoch, iterator in [(1, same), (2, same), (None, iter([3]))]:
                sampler.current = epoch
                if epoch == 2:
                    callback.on_epoch_begin(None, state, None)
                batches, _ = self.get_batch_samples(iterator, 1)
                self.training_step(model, batches[0])
                callback.session.step()
            callback.on_train_end(None, state, None)

    sampler, trainer, sink = Sampler(), Trainer(), tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, auto_step=False, batch_refs=True, ids=lambda batch: [batch])
    try:
        trainer.train(callback)
    finally:
        callback.close()
    assert "training_step" not in vars(trainer) and "get_batch_samples" not in vars(trainer)
    assert [row["data"]["batches"] for row in sink.records] == [1, 1, 1]
    epochs = [row["data"].get("sampler_epoch") for row in sink.records]
    assert epochs == [1, 2, None]


def _trainer_sampler_epochs(tmp_path, samples, *, sampler=None, resume_after=None, **arguments):
    """The `sampler_epoch` of each step a Trainer records (None where the key is absent), with batches of 2; with
    `resume_after`, a first Trainer saves after that many steps and the recorded one resumes from it."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    class Trainer(transformers.Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return sampler if sampler is not None else super()._get_train_sampler(*args, **kwargs)

    ids = arguments.pop("ids", None)
    common = dict(per_device_train_batch_size=2, report_to="none", disable_tqdm=True, use_cpu=True, seed=42,
                  learning_rate=0.01)
    resume = None
    if resume_after is not None:
        first = {key: value for key, value in arguments.items() if key not in ("max_steps", "num_train_epochs")}
        first.update(common, max_steps=resume_after, save_strategy="steps", save_steps=resume_after)
        Trainer(model=_Model(), args=transformers.TrainingArguments(output_dir=str(tmp_path), **first),
                train_dataset=_Sized(samples)).train()
        resume = str(tmp_path / f"checkpoint-{resume_after}")
    sink = tensorquill.MemorySink()
    trainer = Trainer(model=_Model(), args=transformers.TrainingArguments(
        output_dir=str(tmp_path), save_strategy="no", **common, **arguments), train_dataset=_Sized(samples),
        callbacks=[TensorQuillCallback(sink=sink, batch_refs=True, ids=ids, run_id="epochs")])
    trainer.train(resume_from_checkpoint=resume)
    return [record["data"].get("sampler_epoch") for record in sink.records]


class _Sized(_Indexed):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return self.samples


class _OwnEpochs(torch.utils.data.Sampler):
    """A sampler with an epoch scheme of its own: set_epoch(e) makes its epoch 10 * e + 7, and it moves its epoch on
    by one when a pass ends."""

    def __init__(self, samples):
        self.samples, self.epoch = samples, 7

    def set_epoch(self, epoch):
        self.epoch = 10 * epoch + 7

    def __iter__(self):
        yield from reversed(range(self.samples))
        self.epoch += 1

    def __len__(self):
        return self.samples


@pytest.mark.parametrize(("samples", "options", "want"), [
    (9, dict(num_train_epochs=2, gradient_accumulation_steps=2), [0, 0, 0, 1, 1, 1]),
    (8, dict(num_train_epochs=2, gradient_accumulation_steps=4), [0, 1]),
    (8, dict(num_train_epochs=2, gradient_accumulation_steps=2,
             ids=lambda batch: [int(v) for v in batch["x"][:, 0]]), [0, 0, 1, 1]),
    (10, dict(max_steps=6, gradient_accumulation_steps=2, resume_after=2), [0, 1, 1, 1]),
    (8, dict(num_train_epochs=2, train_sampling_strategy="sequential"), [None] * 8),
    (6, dict(num_train_epochs=2, gradient_accumulation_steps=3, sampler="own"), [7, 17]),
], ids=["short-last-batch", "whole-pass-in-one-fetch", "ids", "resumed-mid-epoch", "unknown", "own-sampler"])
def test_the_trainer_records_the_epoch_its_sampler_drew_each_pass_with(tmp_path, samples, options, want):
    """Each step's sampler epoch is the sampler's own epoch when its pass began, read before the pass's first fetch:
    not the next pass's, which Accelerate's sampler (and the own sampler here) moves to as its pass ends, while the
    loader's read-ahead has already ended the pass at the last fetch. Before the fix (c181cb2c, which recorded as
    cb90e4a5) these read [0, 1, 1, 1, 2, 2], [1, 2], [0, 1, 1, 2], [1, 1, 1, 2], all None, and [8, 18]."""
    options = dict(options)
    if options.get("sampler") == "own":
        options["sampler"] = _OwnEpochs(samples)
    assert _trainer_sampler_epochs(tmp_path, samples, **options) == want


def test_sampler_info_keeps_what_it_cannot_tell_unknown():
    own = _Own(range(4))
    assert tensorquill.sampler_info(DataLoader(list(range(4)), sampler=own)) == (own, None, None)
    assert tensorquill.sampler_info(object()) == (None, None, None)
