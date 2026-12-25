# TensorQuill capture SDK

The Python package of TensorQuill, a debugger for PyTorch training runs. It records what happens inside a PyTorch model during training, cheaply enough to leave on, and in a way that survives `torch.compile`. Its detectors say what went wrong, where and from which step, and say for each kind of incident whether it was checked at all. Its readers show the result: the command line, a read-only MCP server for a coding agent, run comparison and the browser page. `python -m tensorquill serve` starts the ingest server ([server/README.md](../server/README.md)) with the detectors beside it.

> [!WARNING]
> **In development.** 0.1.0 is being prepared and is not on PyPI. Interfaces, file formats and the protocol between the SDK and the server can still change without notice.

- [Run TensorQuill on your own job](RUN_ON_YOUR_JOB.md): adding it to a training job, framework by framework, and reading what it found.
- [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md): the page to give a coding agent that reads TensorQuill evidence.
- [VERIFICATION.md](VERIFICATION.md): what has been run, and on what hardware.

## Install

Python 3.11 or later and PyTorch 2.6 or later. Until 0.1.0 is published, install from a clone as the [front page](../README.md#install) shows. The only required Python dependency is `pyarrow`. Supported platform wheels include the server program. Everything else is an extra:

| Extra | Brings |
| --- | --- |
| `torch` | PyTorch, for capture. Without it the package installs the readers alone, and `tensorquill.init` says in one line what to install |
| `lightning` | Lightning, for its callback |
| `huggingface` | `transformers` and `accelerate`, for the `Trainer` callback and the Accelerate integration |
| `nvml` | NVML readings for `init(..., system=True)` |
| `mcp` | the MCP server |
| `dev` | pytest |

The `flight` extra still names `pyarrow` and adds nothing.

## Quick start

```python
import tensorquill

model.to(device)
session = tensorquill.init(model, routers={"blocks.3.router": 128})  # before the first compiled call
# Router load only, cheap enough to leave on. For debugging, add capture="full".
model = torch.compile(model)

for batch in loader:
    loss = model(batch).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()        # TensorQuill counts the step here

session.close()
```

Each optimizer step becomes one JSON line in `tensorquill-out/<run_id>.rank<rank>.jsonl`. On rank 0, `init` says on standard error which file it writes and the command that reads it, and `close()` prints the command that serves the UI page over its folder (`python -m tensorquill serve --records <folder> --ui`); `init(quiet=True)` or `TENSORQUILL_QUIET=1` leaves the two lines out.

Save progress at an update boundary. The training program chooses the checkpoint and restores training state before opening capture.

```python
checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "tensorquill": session.state_dict()}
torch.save(checkpoint, path)

# In the restarted process, with a fresh model and optimizer
checkpoint = torch.load(path, weights_only=True)
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
session = tensorquill.init(model, resume_state=checkpoint)
```

After update 499 the saved next step is 500, even if training later reached 799. A new attempt reuses the saved run ID. The first step carries the load once and `resume_position` explains its number. Use `load_records(path, all_attempts=True)` on the records file for the earlier tail. Omit `resume_state` for a new run or a weights-only warm start. A requested resume without a reliable position warns and leaves capture off. An explicit `start_step` (including 0) overrides saved progress. A different explicit run ID invalidates that saved progress. Legacy checkpoints need an independent counter and the original run ID to join earlier history.

A loop with an independently restored count can pass `resume_state=tensorquill.RestoredProgress(trainer_next_step=n)`. The order is explicit start, valid saved progress, translated trainer counter, then a known checkpoint counter. Supply only counts that already mean the next update. An overflow still consumes a step. An observed load inside an existing session leaves numbering alone. Inspect `tensorquill.resume_position(record)` for the selected source or the reason it was unavailable.

For Accelerate, prepare the model and optimizer first. Use a bound watch when saving. On restart use the selected folder, or omit it for automatic checkpoint selection.

```python
from tensorquill.integrations.accelerator import load_accelerator_state, watch_accelerator

progress = load_accelerator_state(accelerator, folder)
session = tensorquill.init(model, resume_state=progress, scaler=accelerator.scaler)
watch_accelerator(session, accelerator=accelerator)
```

Accelerate and the standard Trainer save a small `tensorquill-progress.json` beside a full local checkpoint. Its file identities depend on the original filesystem. A replaced or copied checkpoint may lose this evidence. Trainer can still use a verified restored counter. The [TRL recipe](#trl-sfttrainer-with-lora) uses that counter and an explicit run ID. Save and restore on a stable directory with a single writer. These operations read or replace the companion synchronously at checkpoint boundaries. The training program owns all native files, data order and framework state. OLMo-core retains one-based numbering. Its next step after 500 is 501.

Rules the capture keeps:

- Hooks are registered before the model's first compiled call (before `torch.compile(model)`, or after `Module.compile()` and before the first call, since a module compiled in place is traced at its first call) and stay on the model after `close()`, because removing a hook from a compiled module triggers a recompile. A closed session's hooks do no more work in eager mode, and the next session on the same model with the same options (the same watched modules, routers, probe and device) takes them over, so a second `Trainer.train()` or `fit()` adds no hook and compiles nothing again; a compiled graph keeps the statistics it was traced with between sessions. A session with other options takes the closed session's hooks off and puts its own on, which a compiled model answers with one compilation. A session started after the model's first compiled call cannot read the modules that code calls: it warns once, names them under `layers_not_read`, and the activation checks then read unavailable, not clean. A model that shows no sign of its compilation (one of PyTorch's own class compiled from outside, or called by a compiled function) is reported from what was seen: an optimizer at work on its parameters and no watched module read on the first steps recorded, which a model that was not called on those steps, or whose forward calls none of the modules TensorQuill chose, reads as too. Modules named in `layers=` are left to the reader, which names those no record carries. The hooks a closed session leaves go with the model when it is collected. No graph breaks and no recompiles of the model's own compiled code. On blocks compiled one by one (`Module.compile` on each block) the statistics hook is a compiled function of TensorQuill's own: one entry, a second from the first forward run in evaluation mode without gradients between steps, since PyTorch compiles a function again when the gradient mode changes, and three at most, for any number of blocks. A recompile log names it there once, with the reason `grad_mode`.
- Training never waits for the writer, and capture raises nothing into the training loop. When the sink fails or the writer's bounded queue fills, capture stops with one warning and training goes on.
- Nothing adds a GPU sync to the training thread: statistics stay on the device until the flush, every `every` steps (50 by default).
- A router or module that cannot be read is refused by name with a reason and reported as not checked. It is never written as zeros.

### What the training integrations record

Use `metrics=True` and `record_folder=True` independently on the Lightning or Trainer callback, or on `watch_accelerator`. Both default to off. A folder can reveal names from the local path. For Accelerate, bind the watch with `watch_accelerator(session, accelerator=accelerator, ...)` to identify the loop.

Use `import tensorquill as tq`, `s = tq.init(model, ...)` and `from tensorquill import router_registry as rr`.
Paths starting with `r` and `i` are relative to `tensorquill.readers` and `tensorquill.integrations`.
Import each named submodule, class or function from its indicated path. For example, import
`tensorquill.capture_updates` before using its reader classes. `Router` means `tq.Router`.
`Entry` and `Layout` come from `rr`. A bare keyword belongs to `init`. An ellipsis indicates omitted arguments.

**L** is PyTorch Lightning, **H** is Hugging Face Trainer, **A** is Accelerate, **O** is OLMo-core and **T** is TorchTitan 0.4.0.
**Core** means the same SDK behavior when configured through L, H or O init arguments or your own A session.
It does not imply a callback supplies the input. **Loop** means explicit work. **After capture** takes ordinary
loop records or derived data and requires no integration. Test paths are relative to `sdk` and identify the
function across its parameter cases. Some tests need optional dependencies. See [verification](VERIFICATION.md)
for the separate hardware checks.

| Capability | Public call for a plain loop | Named reader where applicable | Integrations that wire it | Existing plain-loop test |
|---|---|---|---|---|
| Open a capture | `tq.init(model)` returns `tq.Session` when active. Use a with block or `s.close()` after the last update. | — | L `i.lightning.TensorQuillCallback` at fit, H `i.huggingface.TensorQuillCallback` at train begin, O `i.olmo_core.TensorQuillCallback` at pre-train. A `i.accelerator.watch_accelerator(s, accelerator=a)` returns `i.accelerator.Watch` on your session. T `i.torchtitan.build_trainer` on the initialized model after startup load. | `tests/test_capture.py::test_optimizer_hooks_count_steps_and_flush_every_n` `tests/test_integration_twins.py::test_lightning_records_match_the_plain_loop` `tests/test_integration_twins.py::test_hugging_face_trainer_records_match_the_plain_loop` `tests/test_integration_twins.py::test_accelerate_records_match_the_plain_loop` `tests/test_olmo_core_callback.py::test_olmo_core_records_match_the_plain_loop` `tests/test_integration_twins.py::test_torchtitan_records_match_the_plain_loop` |
| Turn capture off | `enabled=False` gives `tq.DisabledSession`. Methods do no work, `s.current_phase` is train, `s.next_step` is None. `s.closed` changes at close. | — | L H O forward. A uses your session. T accepts enabled=False. | `tests/test_disabled_session.py::test_a_disabled_session_puts_no_hook_makes_no_file_and_starts_no_thread` `tests/test_session_reads.py::test_a_disabled_session_reads_train_no_step_and_closed_once_closed` `tests/test_disabled_session.py::test_the_disabled_session_has_every_public_attribute_a_real_session_holds` |
| Close after an exception | Use the session as a context manager to preserve the exception. `s.closed` distinguishes closed from stopped. | — | L H O own cleanup. H uses `i.huggingface.TrainEndNotReached` if the cause cannot be identified. A unhooks when you close. T closes with its trainer. | `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_training_that_raises_closes_the_session_with_the_outcome` `tests/test_session_reads.py::test_closed_is_false_until_close_and_a_stop_alone_leaves_it_open` |
| Stop a failed observation | `s.stop(error)` stops capture. Inspect `s.writer_error` for writer failures. Still call `s.close()`. | — | L H A O can stop on observation failures. T stops on ambiguous boundaries. | `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_an_error_in_the_loops_own_code_stops_capture_with_one_warning_and_training_goes_on` `tests/test_capture_sink_failure.py::test_after_a_stop_no_end_marker_the_cause_kept_and_exactly_one_warning` |
| Identify a run and attempt | `run_id=`, `tq.resolve_run(run_id)`, `s.run` (`tq.RunInfo`), `s.attempt` | — | L can supply the logger ID on rank zero. H O forward. A uses yours. T forwards run_id. | `tests/test_tracker.py::test_explicit_run_id_wins` `tests/test_run_manifest.py::test_init_writes_the_manifest_beside_the_records_with_every_field` `tests/test_heartbeat_attempt.py::test_a_heartbeat_carries_its_own_session_attempt_when_another_was_taken_in_between` |
| Describe the run | `project=`, `name=`, `group=`, `tags=`, `config=`, `role=`. Read `s.manifest` after init where available. | — | Core. Supply metadata explicitly. | `tests/test_run_manifest.py::test_init_writes_the_manifest_beside_the_records_with_every_field` `tests/test_run_manifest.py::test_a_sink_with_no_file_writes_no_manifest_and_the_session_still_holds_it` `tests/test_run_role_and_hardware.py::test_a_given_role_is_recorded` |
| Protect run labels and config | `tq.manifest.sanitize_text(text)`, `tq.manifest.sanitize_url(url)`. The same checks run automatically at setup. | — | Core. Includes metadata supplied by integrations. | `tests/test_manifest_redaction_and_budget.py::test_signed_urls_lose_credentials_parameters_and_fragments_even_inside_text` `tests/test_manifest_redaction_and_budget.py::test_private_paths_are_hashless_and_public_ids_and_relative_names_survive` |
| Identify a launch across ranks | Read `s.launch` and `s.launch_read_seconds`. A nonzero rank may learn the launch later. | — | Core when ranks share a launch. | `tests/test_run_id_launch_exchange.py::test_a_store_that_answers_late_gives_null_then_its_answer_never_the_launch_init_read` |
| Choose records and startup notices | `sink=` takes a `tq.Sink` with write and close, such as `tq.JsonlSink(path)` or `tq.MemorySink()`. `quiet=True` suppresses location notices. | — | Core. Custom sinks need not have a file. | `tests/test_capture.py::test_jsonl_sink_writes_standard_json_with_non_finite_values` `tests/test_capture.py::test_optimizer_hooks_count_steps_and_flush_every_n` `tests/test_records_path_said.py::test_quiet_leaves_the_lines_out` |
| Batch writes | `every=` sets `s.every`. `s.flush()` hands off a partial block. CUDA uses pinned transfers by default. Set `pinned_flush=False` for blocking copies. Inspect `s.pinned_flush` for actual use. | — | Core. Explicit flush belongs to the loop. | `tests/test_capture.py::test_optimizer_hooks_count_steps_and_flush_every_n` `tests/test_pinned_flush.py::test_cuda_defaults_to_pinned_transfers_and_records_the_resolved_switch` `tests/test_pinned_flush.py::test_the_records_are_the_same_as_the_blocking_paths_value_for_value` `tests/test_pinned_flush.py::test_every_ring_size_and_a_flush_before_the_ring_fills` |
| Compress or guard local output | `compress="gzip"` selects file compression. `min_free_bytes=` stops capture at the reserve. | — | Core with file output. | `tests/test_lane_gz_server.py::test_a_live_gzip_session_streams_every_record_to_the_server` `tests/test_lane_gz_reserve.py::test_under_the_reserve_capture_stops_with_one_warning_and_training_goes_on` `tests/test_lane_gz_reserve.py::test_the_reserve_off_reads_nothing` |
| Stream and report liveness | `endpoint=`, `heartbeat_seconds=`, `stack_seconds=`. Stream file records, report progress and include stalled stacks when configured. | — | Core. Local beat files also follow heartbeat settings. | `tests/test_lane_gz_server.py::test_a_live_gzip_session_streams_every_record_to_the_server` `tests/test_session_end_and_beat.py::test_the_beat_file_counts_its_writes_and_follows_the_phase_and_the_stop` `tests/test_flight_e2e.py::test_a_rank_stuck_in_a_call_is_reported_with_the_call_it_is_stuck_in` |
| Check setup before training | `tq.scan(model, …, routers=…, frozen_check=…, tokenizer=…, reply_endings=…)` checks the supplied model and options, including tokenizer checks when requested. | `tq.scan(…, update_readers=…)`, `tq.scan(…, router_readers=…)` | Loop calls scan explicitly. | `tests/test_preflight_scan.py::test_a_trainable_parameter_no_optimizer_holds_is_the_invariant_found` `tests/test_reply_terminator_template.py::test_scan_adds_the_template_check_only_when_asked` |
| Compare eager and compiled numerics (experimental) | `tq.compare_compiled(factory, …)` compares the selected blocks and final output on the requested backend. | — | Loop calls it before training. | `tests/test_compiled_comparison.py::test_repeated_shapes_and_changed_weights` |
| Check intended trainability | `tq.scan(model, optimizers, parameter_intent=…)` checks declared parameters, projections and embedding rows. The PEFT reader handles LoRA and TrainableTokens. | — | Loop calls scan before training and again after a confirmed restore. | `tests/test_parameter_intent.py::test_requested_parameters_are_checked_even_when_absent` `tests/test_parameter_intent.py::test_peft_preflight_checks_the_requested_projection_and_rows` |
| Check declared weight ties | `tq.scan(model, weight_ties=…)` compares registered parameters by object, backing storage or exact view. | — | Loop calls scan before training and again after a confirmed restore. | `tests/test_weight_ties.py::test_an_equal_clone_breaks_a_declared_object_tie` `tests/test_weight_ties.py::test_ties_are_checked_only_after_a_successful_restore` |
| Choose capture scope | `capture=`, `layers=`. Inspect `s.device`, `s.layer_names` and `s.param_names`. Default scope is full without routers, router-only with routers. | — | Core. L H can select automatic routers. | `tests/test_capture.py::test_capture_modes` `tests/test_capture.py::test_layer_statistics_match_a_direct_calculation` `tests/test_disabled_session.py::test_the_disabled_session_has_every_public_attribute_a_real_session_holds` |
| Schedule gradients and weights | `grads=`, `weights=`. Inspect `s.grad_every`, `s.weight_every` and `s.weights`. A weight check can also need gradients. | — | Core. Zero cadence disables that schedule. | `tests/test_capture.py::test_gradient_norms_match_and_total_is_their_root_sum_square` `tests/test_capture.py::test_weight_check_cadence_turns_on_gradients_for_its_steps` `tests/test_capture.py::test_weight_norms_learning_rate_start_step_and_top_k` |
| Read a missing gradient | `gradient_readers=` supplies classes tried only after a missing native gradient. `s.record_grads()` captures before clipping. | `tq.Session(…, gradient_readers=…)`, `r.megatron.MegatronGradientReader` by default. Classes supply name, read and optionally begin_read. | Core. O calls before clipping. T reads before clipping. | `tests/test_gradient_readers.py::test_gradient_reader_selection_is_ordered_and_explicit` `tests/test_gradient_read_from_main_grad.py::test_every_gradient_in_main_grad_is_read` `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_each_update_is_recorded_with_the_loops_numbers_norms_before_clipping_and_rates` |
| Count manual routes | `routers=` maps paths to counts or `tq.Router` descriptions. Select IDs or provide logits. | `Router.n_experts` `Router.top_k` `Router.indices` `Router.logits` `Router.scoring` | Loop specifies the mapping. | `tests/test_capture.py::test_expert_counts_sum_to_tokens_and_match_the_router` `tests/test_capture.py::test_float_logit_router_and_moe_stats` `tests/test_routers_auto.py::test_auto_records_equal_the_records_of_the_same_routers_given_by_hand` |
| Select automatic routes | `routers="auto"`, `router_readers=`. Match exact classes, replace the selection or pass an empty tuple to disable matches. | `tq.Session(…, router_readers=…)`, `rr.ENTRIES`, `rr.REGISTRY`, `rr.qualified`, `rr.lookup`, `rr.is_registered`, `rr.resolve`, `rr.Resolution`, `rr.chosen_line` for a successful resolution. `rr.lookup(…, router_readers=…)`, `rr.is_registered(…, router_readers=…)`, `rr.resolve(…, router_readers=…)` | L H request auto on recognized models when omitted. A O need explicit setup. | `tests/test_routers_auto.py::test_an_exact_class_gives_the_entrys_routers_with_n_experts_and_top_k_from_the_configuration` `tests/test_router_readers.py::test_router_choices_are_exact_and_duplicates_are_atomic` `tests/test_router_readers.py::test_registering_a_model_without_config_counts_its_choices` |
| Register a router family | Pass the result of `rr.register(entry, entries=base)` to init. Omit the base to extend defaults, use an empty base to start fresh. | `rr.Entry` `Entry.family` `Entry.heads` `Entry.n_experts` `Entry.top_k` `Entry.layers` `Entry.layers_from` `Entry.layouts` `Entry.scoring` `Entry.source` | Loop supplies the selection. No process-wide mutation. | `tests/test_router_readers.py::test_router_choices_are_exact_and_duplicates_are_atomic` `tests/test_router_readers.py::test_registering_a_model_without_config_counts_its_choices` |
| Specify router outputs | Give `rr.Layout` descriptions in preference order. Positions select top-level slots. Missing logits can leave valid IDs. | `rr.INDICES` `rr.LOGITS` `rr.LINEAR` `Layout.path` `Layout.router` `Layout.form` `Layout.checked` `Layout.owner` `Layout.indices` `Layout.logits` | Core for automatic routes. | `tests/test_router_readers.py::test_registering_a_model_without_config_counts_its_choices` `tests/test_router_readers.py::test_explicit_slots_override_shipped_layout_and_unused_paths_do_not_interfere` `tests/test_router_readers.py::test_router_registry_is_library_neutral` |
| Measure routing entropy | `token_entropy=True` needs readable logits. Sigmoid scoring omits z-loss. | Manual `tq.Router` or selected `rr.Entry` | Core when requested. | `tests/test_token_entropy_capture.py::test_the_mean_equals_a_float64_reference_eager_and_compiled` `tests/test_router_readers.py::test_registering_a_model_without_config_counts_its_choices` |
| Save capture progress | Put `s.state_dict()` under the tensorquill key in the training checkpoint. | — | L and O callback state. H and bound A use a separate file in the checkpoint folder. | `tests/test_resume_progress.py::test_resume_uses_the_selected_checkpoint` |
| Restore an Accelerate folder | A loop can use `tq.RestoredProgress` with the restored state and folder. | — | A `i.accelerator.load_accelerator_state` before capture. | `tests/test_resume_progress.py::test_resume_precedence_and_refusals` |
| Continue a restored run | After restoring training state, use `tq.init(model, resume_state=checkpoint)`. | — | L H O open after restore. H with TRL SFTTrainer uses the restored Trainer count and the supplied run ID. A loads before capture. T starts at the restored engine count plus one. | `tests/test_resume_progress.py::test_resume_uses_the_selected_checkpoint` |
| Forward restored progress | Use `tq.RestoredProgress` with the saved progress and known next coordinates. | — | L H A O translate their own restored state. | `tests/test_resume_progress.py::test_resume_precedence_and_refusals` |
| Read the selected position | `tq.resume_position(record)` on the first resumed step. | — | L H A O. Missing evidence has a reason. | `tests/test_resume_progress.py::test_resume_precedence_and_refusals` |
| Count automatic steps | `auto_step=True` uses optimizer hooks. `s.auto_step` tells the mode. `start_step=` sets initial numbering. Read `s.next_step` without advancing. | — | L H default to trainer progress. L uses saved callback state for multiple optimizers. A forwards the selected folder's progress. O and T use manual steps. | `tests/test_capture.py::test_optimizer_hooks_count_steps_and_flush_every_n` `tests/test_session_reads.py::test_next_step_is_the_number_the_next_implicit_step_takes` `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_a_resumed_loop_continues_its_numbering` |
| Group multiple optimizers | `ends_step=` chooses the automatic ender. `s.is_follower(optimizer)` recognizes a follower in ordinary lead mode. `optimizers=` declares ownership for manual steps. | — | L checks followers. Supply custom grouping yourself. | `tests/test_step_ends_step.py::test_ends_step_puts_an_earlier_optimizers_update_on_the_step_it_ends` `tests/test_checkpoint_manifest_and_is_follower.py::test_with_two_optimizers_the_one_that_steps_second_is_the_follower_from_the_first_steps_end` `tests/test_gradients_read_at_each_optimizers_step.py::test_an_ema_target_with_manual_steps_is_not_named_when_its_stepper_is_given` |
| End steps explicitly | `auto_step=False`, then `s.step(step=n, lr=rates)` or `s.record_step(...)` with loss, norm and outcome. Omit unknown facts. | — | O supplies its own numbers and rates to step. A loop can step manually. L H do not synthesize manual facts. T uses one-based completed updates and pre-schedule rates. | `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_each_update_is_recorded_with_the_loops_numbers_norms_before_clipping_and_rates` `tests/test_onboarding_ergonomics.py::test_record_step_helper_megatron_and_deepspeed_order_and_validation` |
| Report skipped updates | `scaler=` or a known outcome with `s.step(skipped=flag)` or `s.record_step(skipped=flag)`. Accumulation alone proves no update. | `tq.capture_updates.UpdateReader` may supply a skip flag. | L precision-plugin scaler, no general manual flag. H prepared optimizer scaler when present. A loop passes its scaler or reports the outcome. O reads the optimizer skip tensor when available. T has no independent skip flag. | `tests/test_scaler.py::test_skipped_steps_are_counted_and_marked` `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_a_skip_planted_in_an_optimizer_that_skips_by_a_factor_is_on_its_step_and_on_no_other` `tests/test_skip_step_update_reader.py::test_with_no_flag_given_the_readers_flag_reports_a_skipped_update_as_the_optimizers` |
| Count actual microbatches | `s.record_microbatches(n)` replaces the pending automatic count. None restores note counting and clears the rows stated so far. `s.record_microbatches("unknown")` leaves the next update's count unknown, even beside notes. Pass microbatches to `s.step` or `s.record_step`. | — | L completed backwards for ordinary single-optimizer automatic training only. An update whose closure runs again is unknown, even beside notes. H ordinary trained inputs including short groups. A bound watch with count_microbatches=True, one successful external backward per microbatch and no discards. O known shape and token budget. Custom splits or closures need explicit facts. T counts the groups that completed backward, once per completed update. Loss chunks do not count as groups. | `tests/test_torchtitan.py::test_folded_titan_statistics_follow_completed_updates` `tests/test_microbatch_count.py::test_automatic_count_preserves_batch_evidence` `tests/test_lightning.py::test_a_closure_run_again_over_explicit_notes_leaves_that_update_unknown` `tests/test_microbatch_count.py::test_a_count_stated_at_the_step_call_is_on_its_record` |
| Exclude a dry pass | Use `s.not_a_step()` as a context manager or end its marker explicitly. Learning-rate warm-up still trains. | — | L excludes sanity validation. H startup evaluation is real, no separate dry training event. A loop marks its own dry run. O excludes dry batch and metrics. T excludes seed creation, DCP state initialization and validation. | `tests/test_not_a_step.py::test_a_warm_up_inside_the_marker_leaves_every_record_as_a_run_without_it` |
| Capture clipping | `clip_norm=` watches PyTorch clipping. For custom clipping use `s.before_clip(list(model.parameters()))` and the marker’s record(norm), or `s.record_grad_norm(norm, whole=True)` for a job-wide total. | — | L usual PyTorch path. A watches supported L2 calls, also used by H. O supplies the reduced norm when known. T supplies the whole pre-clip norm. | `tests/test_capture.py::test_clip_grad_norm_is_recorded_in_router_only_mode` `tests/test_clip_marker_and_unwatch_loaders.py::test_a_loop_clipping_through_its_own_function_records_what_watch_accelerator_records` `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_a_total_is_marked_the_jobs_only_when_every_call_of_its_update_says_so` |
| Read update sizes | `updates=True`, `update_readers=` maps optimizer instances or types to readers. Read `s.updates`. For manual updates call `s.record_updates(optimizer)` before clearing gradients. | `tq.Session(…, update_readers=…)`, `tq.capture_updates.UpdateReader`, `tq.capture_updates.SGDReader`, `r.olmo_core.SkipStepAdamWReader`. Empty mapping retains providers and built-in Adam. | O supplies the skip-step reader when available and requested, with caller overrides, and records after the step. Others use core selection. T observes AdamW before scheduling when requested. | `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_with_update_sizes_each_applied_update_has_its_size_and_a_skipped_one_has_none` `tests/test_update_readers_wiring.py::test_an_instance_reader_beats_a_type_reader` `tests/test_sgd_update_reader.py::test_each_setting_reads_the_update_the_step_applied` `tests/test_olmo_core_callback.py::test_a_plain_loop_on_skip_step_adamw_registers_the_reader_with_one_call` |
| Check a declared loss weighting | `s.record_training_loss(loss, weighting=declaration)` after each successful backward. Supply the independent sum and supervised target count for that microbatch. | — | Loop only. Supply all contributions explicitly. No automatic declaration. | `tests/test_loss_weighting.py::test_record_training_loss_weighting` |
| Identify a backward loss | `s.record_training_loss(loss, loss_name="train/loss", log=False)` after each successful backward. Pass None to discard the group. | — | H and A use the ordinary Accelerator input, including H in the [TRL LoRA recipe](#trl-sfttrainer-with-lora). L pairs backward events for a single optimizer. O uses the stock total. Each accepts a custom name or opt-out. T logs a scalar only. | `tests/test_training_loss.py::test_training_loss_belongs_to_the_completed_update` |
| Read the training objective | `tq.training_loss(record)` returns the local sum, name and contribution count or the reason it was unavailable. | — | Core. Independent of scalar logs and evaluation. | `tests/test_training_loss.py::test_training_loss_is_independent_of_scalar_delivery` |
| Log current values | `s.log(values)` before the step ends. `mirror_scalars=` can copy tracker values. | — | L logs ordinary loss. A watches backward loss, also for H. L H default mirroring off when forwarding metrics. O forces it off. T logs the rank's backward contribution with mirroring off. | `tests/test_capture.py::test_log_records_scalars_for_the_step_in_progress` `tests/test_scalar_mirror.py::test_wandb_log_after_wandb_init_is_mirrored_once_on_the_current_step` |
| Add values to the completed step | `s.log_after_step(values, add=True)` adds to the latest step while buffered. Omit add to replace keys. After flush it writes only the supplied values as a scalar row. Before the first step it uses the starting coordinate. | — | L follower loss. A backward ending an update. H evaluation when attachable. | `tests/test_scalar_log_late.py::test_log_after_step_keeps_the_follower_loss_on_the_completed_step` |
| Forward metrics as scalar rows | `s.log(values, step=n, whole=True)` marks job-wide values. Omit whole for ordinary metrics. Explicit steps preserve report order without counting a training step. | — | L metrics=True with a logger at a confirmed update. H metrics=True for training and evaluation, otherwise evaluations usually join the preceding row. A bound metrics=True on successful main-process logs with explicit host step. O selected metrics by default, known whole-job marks. T forwards reduced training and validation losses on delivery. | `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_values_logged_late_for_past_steps_are_scalar_rows_on_those_steps_marked_whole_when_told` `tests/test_scalar_log_step.py::test_seq_counts_per_session_from_0_in_the_order_of_the_calls` |
| Mark a pause and progress | `s.set_phase(name)` or `s.phase(name)` as a context manager. Read `s.current_phase` and call `s.tick()` per evaluation batch. | — | L validation, H evaluation and checkpoint phases, O observed evaluations and saves. A loop marks its own. T marks actual validation and checkpoint saves. | `tests/test_session_reads.py::test_current_phase_follows_set_phase_and_nested_phases_and_comes_back_after_a_raise` `tests/test_phases.py::test_a_committed_step_ends_a_pause_and_ticks_count_as_work` `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_an_evaluation_under_the_eval_phase_is_said_by_the_beat_file_and_left_out_of_the_next_steps_time` |
| Time fetching | `data_wait=True`, `s.watch_loaders()`, `s.unwatch_loaders()`, or `s.time_data(iterable)` for explicit timing. | — | L H enable by default. A watch times by default. O needs configuration. | `tests/test_datawait.py::test_watch_loaders_times_the_fetch_not_the_move_and_restores_on_close` `tests/test_clip_marker_and_unwatch_loaders.py::test_steps_while_unwatched_carry_no_data_wait_and_the_timer_is_taken_out` `tests/test_datawait.py::test_time_data_wraps_any_iterable_and_is_not_counted_twice` |
| Observe host and device statistics | `system=True` requests allocator and NVML readings when available. | — | O defaults on. Other loops opt in. | `tests/test_system.py::test_off_by_default_and_on_a_cpu_model_unavailable_once` `tests/test_system.py::test_each_flush_adds_one_reading_memory_on_the_training_thread_nvml_on_the_writer` |
| Record batches and samples | `s.data(...)` records a microbatch. Opt in to record sample references for [incident batches](#batches-on-numerical-incidents). Use `tq.batch_hash(*batches)` for identifiers or iterate `s.watch_loader(loader)` to pair batches with sampled indices. | — | H with batch options. Other loops supply notes or watch a loader. T records physical slots, padding and supervised targets separately from the folded text microbatch. Labels are already aligned. | `tests/test_torchtitan.py::test_folded_titan_groups_keep_slots_padding_and_targets_separate` `tests/test_data_progress.py::test_watch_loader_hashes_the_indices_of_each_batch` `tests/test_data_progress.py::test_micro_batches_and_steps_without_a_batch` `tests/test_batch_hash.py::test_c16_different_batches_hash_apart` |
| Follow a sampler through prefetch | `tq.sampler_info(loader)` and `tq.tap_sampler(sampler)`. Use the handle’s skip_batches, pop_indices in training order and close. | — | H for batch references when observable. Loop must consume in order. | `tests/test_sampler_tap.py::test_sampler_info_reads_the_sampler_that_draws_its_shuffle_and_rank` `tests/test_sampler_tap.py::test_a_tap_draws_nothing_ahead_and_hands_out_prefetched_batches_across_steps_and_passes` `tests/test_sampler_tap.py::test_a_skip_set_after_prefetch_began_drops_the_queued_prefix_once` `tests/test_sampler_tap.py::test_a_tapped_sampler_pickles_and_copies_as_its_own_class_and_close_gives_its_class_back` |
| Identify a dataset | `dataset_readers=` for watched inputs, or `tq.data.dataset_info(dataset, ...)` with a session or explicit classes. Explicit facts win. | `tq.Session(…, dataset_readers=…)` `tq.data.dataset_info(…, dataset_readers=…)` `tq.data.dataset_info(…, session=…)` `r.huggingface.HuggingFaceDatasetReader`. Empty keeps plain fields. | H uses session choices with batch metadata. Others need explicit loader or helper use. | `tests/test_dataset_readers.py::test_dataset_identity_follows_the_selected_readers` `tests/test_dataset_readers.py::test_identity_on_records_and_old_incidents_is_unchanged` `tests/test_dataset_readers.py::test_plain_dataset_conventions_without_library_metadata` |
| Check packed targets | `s.data(batch=batch, packed=layout)` checks [positions and masked targets](#packed-targets). | — | Explicit in the training loop. | `tests/test_packed_targets.py::test_missing_reset_uses_original_lengths` `tests/test_packed_targets.py::test_shifted_targets_are_read_once` `tests/test_packed_targets.py::test_padding_uses_real_extent` |
| Compare training with a declared batch plan | `tq.init(model, batch_plan={…})` with `s.watch_loader(loader)` or `s.data(…, batch_units={…})`. In a loop that fetches ahead, use `s.loader_pass(loader)`. See [declared batch plan](#declared-batch-plan). | — | H counts the batches it trains through a loader pass. L counts completed backwards and reads their rows. O gives the count and rows of the split it trained. A needs your session to note the prepared loader. T gives microbatch counts. | `tests/test_batch_plan_capture.py::test_a_prefetching_loop_records_what_a_loop_over_a_watched_loader_does` `tests/test_batch_plan.py::test_the_declared_plan_is_compared_with_what_was_trained` `tests/test_batch_plan.py::test_each_planted_fault_is_found_alone_at_its_step` `tests/test_batch_plan.py::test_a_tail_is_proven_and_never_by_a_clean_close` |
| State the rows of counted microbatches | After each trained microbatch, `s.record_batch_rows(batch=batch)` or `s.record_batch_rows(rows=n)`. With neither argument the rows are unknown. Give the update's count to `s.step`, `s.record_step` or `s.record_microbatches`. | — | L after each backward of an automatic batch when the plan has rows. O for each microbatch of the split it trained. H reads rows through its loader pass. A leaves the calls to your loop. T observes no rows. | `tests/test_batch_plan_boundaries.py::test_rows_stated_beside_an_independent_count_are_compared` `tests/test_batch_plan_boundaries.py::test_batch_rows_never_duplicate_explicit_training_data` |
| State the updates done before a session | `completed_updates=` with `start_step=` or `resume_state=`, when the first step's number is not the number of updates done. Give a count you have checked, 0 included, or `completed_updates="unknown"`. Only a batch plan reads it. | — | O and T supply it with a plan. After a restore without a saved count, O leaves the total unavailable. L and H start at the trainer's count of updates and need none. A uses your session. | `tests/test_batch_plan_boundaries.py::test_batch_plan_labels_do_not_count_as_completed_updates` `tests/test_batch_plan_boundaries.py::test_a_resume_counts_the_updates_done_before_it_once` |
| Check reply terminators | Give `tq.reply_endings.reply_endings_for(batch, spec)` as reply_counts to `s.data`. Use `tq.scan` for the separate template check. | — | H with reply_endings and observable inputs. Otherwise explicit. | `tests/test_reply_terminator_rule.py::test_a_plain_loop_finds_the_masked_terminator_at_its_step_and_microbatch` `tests/test_reply_terminator_template.py::test_scan_adds_the_template_check_only_when_asked` |
| Record checkpoint events and locations | `s.checkpoint(state, ...)`, `s.checkpoint_manifest(manifest, ...)` or `s.checkpoint_files(path, ...)`. Pass path for known file identity, folder or record_folder=True to disclose a redacted location. | `checkpoint_readers=` selects interpreters for raw state or files. Prepared manifests keep their interpretation. | L standard synchronous writer saves and fit restores, known parent opt-in, no queued confirmation. H confirmed writer saves and known load destinations. TRL SFTTrainer exposes the load but its wrapped save is unconfirmed. A resolved main-writer saves and resolved loads, no confirmed sharded completion. L H A O opt into location with record_folder=True, bind A. O reports completed async saves with known step. T confirms native synchronous DCP saves and full restores. Known locations require record_folder=True. | `tests/test_checkpoint_manifest_and_is_follower.py::test_mapping_checkpoint_folder_keeps_identity` `tests/test_checkpoint_manifest_and_is_follower.py::test_a_note_taken_before_init_records_the_load_checkpoint_records_but_its_state_id` `tests/test_plain_loop_makes_the_olmo_core_callbacks_calls.py::test_a_checkpoint_folder_is_on_the_record_with_its_kind_step_and_folder_and_unread_contents_are_said` |
| Interpret saves and restores | `checkpoint_readers=` selects classes. Use `tq.checkpoint_manifest(state)` and `tq.load_manifest(state, model)` before init. An explicit empty layout prevents historical inference. | `tq.Session(…, checkpoint_readers=…)` `tq.checkpoint_manifest(…, checkpoint_readers=…)` `tq.load_manifest(…, checkpoint_readers=…)`. Defaults in order `r.huggingface.HuggingFaceCheckpointReader` `r.accelerate.AccelerateCheckpointReader` `r.lightning.LightningCheckpointReader` `r.peft.PeftCheckpointReader` `r.torchdata.TorchDataCheckpointReader` | L passes selected readers on restore. H A O use the session’s directory handling. Only matching evidence is read. T leaves native DCP contents unverified. | `tests/test_checkpoint_readers.py::test_checkpoint_readers_preserve_shipped_records` `tests/test_checkpoint_readers.py::test_checkpoint_history_and_statements_agree` `tests/test_checkpoint_readers.py::test_checkpoint_saved_names_and_config_identity` `tests/test_checkpoint_readers.py::test_loader_state_follows_checkpoint_selection` |
| Compare resume settings | Pass `tq.training_config(...)` or `tq.resume_config.build_config(...)` as resume_config on save and load. | — | H opt-in via `i.huggingface.trainer_config`. Otherwise supply snapshots explicitly. | `tests/test_resume_config.py::test_a_live_optimizer_gives_the_configured_rate_not_the_scheduled_one` `tests/test_resume_config.py::test_aliases_normalize_to_one_value` `tests/test_resume_config.py::test_a_changed_accumulation_at_a_resume_is_an_observation_at_the_first_resumed_step` |
| Check frozen parameters | `frozen_check=`, `frozen_samples=`. Declare expected changes with `s.frozen_change(reason)` or `s.rebaseline_frozen()` after a change. | — | Core when requested. The loop declares changes. | `tests/test_frozen_weights_capture.py::test_a_silent_in_place_write_under_no_grad_at_a_sampled_position_is_found_in_its_window` `tests/test_frozen_weights_capture.py::test_load_state_dict_a_dtype_change_and_the_declared_transitions_take_new_baselines` |
| Select low-precision elements (experimental) | `tq.UpdateRounding(name, parameter, …)` selects fixed elements. | — | Loop constructs a sampler before use. | `tests/test_update_rounding.py::test_fixed_indices_and_history` |
| Sample intended changes (experimental) | `tq.UpdateRounding.before(…)` samples the independent change and rounding policy. | — | Loop supplies intent before the update. | `tests/test_update_rounding.py::test_known_rounding_boundaries` |
| Sample stored results (experimental) | `tq.UpdateRounding.after(…)` pairs the parameter, master and application flag. | — | Loop observes the completed update. | `tests/test_update_rounding.py::test_applied_skipped_and_master` |
| Read sampled changes (experimental) | `tq.UpdateRounding.report(…)` returns the latest measurement. | — | Loop reads a local report. | `tests/test_update_rounding.py::test_sample_denominators` |
| Probe a fixed input | `probe=`, `probe_every=`, `probe_head=`. `s.probe_every` gives cadence. Supply a head name or disable head reads with False. | — | Loop supplies the probe to core. T forwards the probe. Chunked loss runs the head outside the probe, so head measurements are unavailable. | `tests/test_torchtitan.py::test_titan_training_reuses_regions_after_the_probe` `tests/test_probe.py::test_probe_runs_on_cadence_and_records_histograms_and_attention` `tests/test_head_probe.py::test_the_head_is_found_only_when_named_or_reported_and_otherwise_not_read` `tests/test_head_probe.py::test_head_numbers_are_in_the_probe_record_and_in_the_evidence` |
| Read attention during a probe | `attention_readers=` takes instances. Empty retains native SDPA. Only the Hugging Face switch is implicit. Flash observation and OLMo-core backend substitution are opt-in. | `tq.Session(…, attention_readers=…)` `tq.probe.AttentionReader` `r.huggingface.HuggingFaceAttentionReader` `r.flash_attn.FlashAttentionReader` `r.olmo_core.OlmoCoreAttentionReader` | Core with a probe. No integration guarantees kernel visibility. | `tests/test_flash_attention_reader.py::test_attention_selection_and_manifest` `tests/test_flash_attention_reader.py::test_flash_call_matches_sdpa` `tests/test_attention_reader.py::test_a_reader_written_here_gives_a_plain_loops_own_kernel_the_attention_statistics_of_pytorchs_call` `tests/test_olmo_core_attention_reader.py::test_with_the_reader_the_probe_records_each_attention_block_and_says_the_backend_was_switched` |
| Observe replicas | `replica_group=`, `replica_params=`, `replica_every=`, `replica_projection=`. Read `s.replica_names` and `s.replica_every`. Scheduled observations stay local. | — | Loop supplies the replica group and selection. | `tests/test_distributed.py::test_replica_params_compares_only_replicated_weights` `tests/test_distributed.py::test_session_records_the_projection_unless_switched_off` `tests/test_evidence.py::test_replica_drift_check_runs_every_replica_every_steps` |
| Compare replica probes | `replica_probe=True` with a common probe and group on participating ranks. | — | Explicit core configuration on each rank. | `tests/test_replica_probe_capture.py::test_the_record_holds_each_block_signed_and_its_numbers` |
| Record an explicit replica spread | `s.record_replica_spread(group)`, `tq.replica_spread(params, group)`, or `tq.parameter_fingerprints(params)` and `tq.spread_from_fingerprints(allfp)` after gathering. Coordinate collective calls. | — | Loop coordinates ranks or supplies the result. | `tests/test_replica_observation_writer.py::test_an_explicit_gather_says_what_it_covers` `tests/test_distributed.py::test_weight_drift_and_sign_flip_are_caught` `tests/test_capture_raises.py::test_the_gathered_table_reads_every_dense_parameter_as_before_and_flags_the_rest` `tests/test_replica_spread_gather.py::test_sdk22_public_replica_spread_on_a_parameter_it_cannot_read_gives_nan_and_says_why` |
| Report a capture problem safely | `tq.warn_safely(message)` and `tq.brief_error(error)` report a warning and shorten an error. | — | L H A O use safe diagnostics. A loop can use the same helpers. T uses safe diagnostics. | `tests/test_warn_safely_and_brief_error.py::test_brief_error_gives_the_type_and_message_cut_to_200_characters` `tests/test_warn_safely_and_brief_error.py::test_under_an_error_filter_warn_safely_logs_and_a_failing_handler_does_not_raise` |
| Read records and summarize incidents | `tq.load_records(source)`, `tq.build_evidence(source)`, `tq.first_incident(evidence)`, `tq.incident_summary(evidence)`. Look up logged context with `tq.scalar_context(records, step)`. | — | After capture | `tests/test_evidence.py::test_build_evidence_detects_moe_collapse_and_formats_table` `tests/test_evidence.py::test_non_finite_and_replica_drift_detectors_from_capture_session` `tests/test_evidence.py::test_incidents_carry_logged_scalars` |
| Find activation anomalies | `tq.detect_activation_anomalies(records)` for captured layers. | — | After capture | `tests/test_evidence.py::test_activation_detectors_on_planted_failures` |
| Find gradient and update spikes | `tq.detect_grad_spikes(records)`, `tq.detect_update_spikes(records)` for the respective histories. | — | After capture | `tests/test_evidence.py::test_grad_spike_names_the_parameter_where_it_started` `tests/test_validation_findings.py::test_an_applied_update_spike_on_a_falling_gradient_is_dated_at_its_step` |
| Check stalled weights and trends | `tq.detect_stalled_weights(records)` for stalls. `tq.weight_norm_trends(records)` and `tq.head_logit_trends(records)` describe observed changes. | — | After capture | `tests/test_evidence.py::test_stalled_weights_detector_and_skipped_steps` `tests/test_evidence.py::test_weight_norm_trends_are_numbers_by_kind_and_never_an_incident` `tests/test_head_probe.py::test_head_numbers_are_in_the_probe_record_and_in_the_evidence` |
| Check rank disagreement | `tq.detect_replica_drift(records)` for measured spread. `tq.detect_duplicate_batches(records)` for comparable rank inputs. | — | After capture | `tests/test_evidence.py::test_non_finite_and_replica_drift_detectors_from_capture_session` `tests/test_data_progress.py::test_two_ranks_drawing_the_same_batch_are_duplicates` `tests/test_replica_reader.py::test_old_records_keep_todays_verdict_in_the_legacy_list` |
| Compare memory readings | `tq.latest_memory(records)` per rank, then `tq.detect_memory_imbalance(latest)` across ranks with readings. | — | After capture | `tests/test_evidence_system.py::test_build_evidence_lists_them_with_the_logged_loss_and_what_was_not_checked` `tests/test_evidence_system.py::test_nothing_without_readings_and_nothing_on_the_decoys_alone` `tests/test_evidence_system.py::test_memory_imbalance_names_the_ranks_well_above_the_median` |
| Inspect expert load | `tq.effective_overload_threshold(...)`, `tq.detect_starved_experts(samples)`, `tq.expert_load_table(evidence, step, layer)` on routing evidence. | — | After capture | `tests/test_evidence.py::test_imbalance_rule_allows_balanced_two_expert_router_and_preserves_bakeoff` `tests/test_evidence.py::test_starved_expert_is_flagged_after_a_full_window` `tests/test_evidence.py::test_build_evidence_detects_moe_collapse_and_formats_table` `tests/test_evidence.py::test_detect_starved_experts_returns_each_experts_first_flag` |
| Color routing samples | `tq.routing_colors(sample)` uses `tq.DEAD_COLOR`, `tq.IDLE_COLOR`, `tq.STARVED_COLOR` and `tq.MISSING_COLOR` for distinct states. | — | After capture | `tests/test_evidence.py::test_missing_routing_data_and_mixed_expert_counts` `tests/test_evidence.py::test_zero_token_expert_not_flagged_as_dead_is_idle_not_red` `tests/test_evidence.py::test_starved_expert_is_flagged_after_a_full_window` |
| List and compare runs | `tq.list_runs(source)`, `tq.compare_runs(*runs)` for saved runs. | — | After capture | `tests/test_runs_compare.py::test_two_runs_of_one_project_are_listed_under_it_by_name_and_an_older_run_under_uncategorized` `tests/test_runs_compare.py::test_part_1_lists_each_setup_field_and_config_key_that_differs_and_leaves_out_a_run_without_a_manifest` |

Identify the scalar that actually reached backward. For two equally weighted microbatches, use this pattern inside the accumulation loop, before the optimizer step.

```python
term = loss / 2
try:
    term.backward()
except BaseException:
    session.record_training_loss(None)
    raise
session.record_training_loss(term)
```

Supply the weighted term before AMP scaling. With a scaler, call `scaler.scale(term).backward()` and still record `term`. Call the observer outside compiled code. Cancel the whole group when discarding gradients or abandoning an update. Each completed update, including a scaler skip, consumes its own sum. The result is local to this rank. A short group has its actual contribution count. An unavailable input, conflicting name or unsupported tensor invalidates the group. The reader returns `not_checked` with a reason for missing evidence, including old records. It spells nonfinite values as `nan`, `inf` and `-inf` strings.

To check an unweighted hard-target NLL, supply one declaration per successful backward in the same update. Use the same forward and the actual eligible targets after shifting and masking. For example, when `total` is a sum and `window_count` is the number of eligible targets across the update on one rank, the call outside compiled code is

```python
term = total / window_count
term.backward()
session.record_training_loss(term, weighting={
    "objective": "token_mean", "precision": "float32", "rank_reduction": "local",
    "loss_sum": total, "target_count": count,
})
```

`loss_sum` must be the independent nonnegative sum before division and `target_count` the exact integer count in **this microbatch**. Never reconstruct a numerator from a reported mean. Supply host numbers or dense one-element tensors. Certify `float32` or `float64` normalization and supply floating tensors at least that precise. Use the pre-AMP term after all weighting. Own the whole group and disable automatic loss observations if using an integration. Omit `weighting` throughout to leave the check off. A missing independent pair, conflicting declarations, low precision, undefined denominator or incomplete group leaves the requested check under `not_checked`. This includes a fused or composite loss without matching independent totals. Sequence means are unsupported.

`token_mean` divides the total loss by the total count. `microbatch_mean` averages the actual microbatch means, including a short final group. For `local` compare the rank's backward sum. For ordinary DDP use `ddp_mean` to average those sums once. For a replicated global objective use `global` to compare one identical copy. In either distributed case supply `world_size` and a shared nonblank `window_id` unique to this update across launches. Partition the independent totals across ranks 0 through `world_size - 1`, including a zero sum and count for a confirmed empty rank. Use the all-ranks view to see the result. No additional collective runs.

`loss_weighting` reports comparisons, omissions and the last result. The first absolute difference above `(8 + 2m) × ε × max(1, abs(expected))` raises `loss_weighting_mismatch` for `m` contributions and ε of 2⁻²³ or 2⁻⁵² respectively. A skipped optimizer update retains the observation. Agreement checks the supplied numbers only. The caller establishes their provenance.

An identified NaN or infinity raises `non_finite` even on a skipped update with finite gradients. The first affected record names every source seen there. If a different source fired earlier, `training_loss.first_non_finite` still gives the first bad loss. Each training record counts once. When a rank supplies or attempts to identify a loss, its missing observations appear under `not_checked`, including earlier gaps. A refused observation sets `training_loss_requested` on that step. Records without any request retain their existing layer and gradient checks.

Pass `log=True` to include the same sum in the scalar series only when the update commits. Canceling the group also discards its staged scalar. Explicit logged values keep their own precedence. Continue using `session.log` to display independent scalar values. Tracker values, evaluation, `record_step(loss=...)` and scalar-only rows have no authority over training-loss identity. The integrations preserve their existing series and accept a custom `loss_name` or None to opt out of their own loss observation. OLMo-core observes the complete backward loss, including auxiliary terms, independently of its reduced metrics. Custom train modules, multi-optimizer Lightning grouping and opaque backward engines can lack identified evidence.

With metric forwarding, Lightning and Trainer use `trainer/<key>` for training logs and disable tracker mirroring by default. Trainer keeps evaluation names such as `eval/loss`. Its interval loss can differ from `train/loss`, the accumulated backward loss for one update. Accelerate keeps the loop's names. Use `init(mirror_scalars=False)` when forwarding the same stream. These reports use `session.log(values, step=n)` and never count as training steps. Multiple genuine reports at one step keep their order.

For a Lightning resume with several optimizers, Lightning counts each optimizer call. TensorQuill can group follower optimizers with the lead, while separate scaler updates can produce separate records. A full Lightning fit checkpoint retains the callback's count. A legacy single-optimizer restore can use the checkpoint's global count. With multiple optimizers and no saved progress, capture stays off unless you provide a known `start_step`. Learning-rate warm-up always counts as training.

Use one callback per active trainer. Bind only one session to an Accelerator. If the loop clears gradients early, steps inside backward, or continues after an interruption outside `accelerator.accumulate`, report its own counts and losses explicitly. For a second fit, use a fresh OLMo-core callback and a fresh model for compiled training. The Lightning and Trainer callbacks warn and leave capture off when they recognize reuse of a model they have already seen in compiled training. They cannot identify every model compiled outside the trainer.

### Recording the same run in a plain loop

A plain PyTorch loop can record everything each integration records. Start with `tensorquill.init(model, ...)` and close the session after the last update. Pass the same `run_id`, `start_step`, `scaler` and capture options. By default the optimizer hooks count steps, and PyTorch's `clip_grad_norm_` supplies the norm before clipping.

To reproduce the [integration behavior](#what-the-training-integrations-record) in your loop, follow the steps for your trainer.

**Lightning.** Use `init(data_wait=True)` and `session.log` for the accumulated loss. For a second optimizer, check `session.is_follower` and add its loss with `session.log_after_step(..., add=True)`. Use `session.checkpoint` for a save and `session.checkpoint_manifest` with `tensorquill.data.load_manifest` for a restore. With a [declared batch plan](#declared-batch-plan), call `session.record_batch_rows(batch=batch)` after each backward and give the count to `session.record_microbatches`.

**Hugging Face Trainer.** Record loss, clipping and loader time as for Accelerate. Use `tensorquill.sampler_info` and `tensorquill.tap_sampler`, then `session.data(tap.pop_indices(), batch=batch, batch_ref=True, ...)` for each microbatch in training order. Pass `reply_counts` from `tensorquill.reply_endings.reply_endings_for` when checking replies. With a [declared batch plan](#declared-batch-plan), make those notes through `session.loader_pass(loader)`. Use `session.log_after_step` for evaluation values and `session.checkpoint_files` for saves and loads, with `resume_config` from `tensorquill.resume_config.build_config` when comparing settings.

**Accelerate.** Use `session.watch_loaders()` for fetch time. After each successful backward pass, give `session.log` the running sum of losses divided by the accumulation count. If backward itself ends the step, use `session.next_step` to detect it and `session.log_after_step(..., add=True)` for that contribution. For custom clipping, call `session.before_clip` and the returned marker's `record(norm)`. Use `session.checkpoint_files` for saves and loads.

**OLMo-core.** Use `init(auto_step=False, system=True, mirror_scalars=False)` and exclude the dry run with `session.not_a_step()`. Call `session.record_grads()` before clipping, `session.record_grad_norm(norm, whole=True)` for the total and, with update tracking, `session.record_updates(optimizer)` before clearing gradients. Pass the step, rates, skip flag and microbatch count to `session.step`. Use `session.log(values, step=n, whole=...)` for metrics and `session.checkpoint_files(..., after_step=n)` for checkpoints. Set `record_folder=True` on the callback or the plain call to include the location. With a [declared batch plan](#declared-batch-plan), pass `completed_updates=` to `init` and call `session.record_batch_rows(rows=n)` for each microbatch of the split. See [OLMo-core](#olmo-core) for the optimizer reader and timing.

**TorchTitan 0.4.0.** For the standard dense Llama 3 trainer, use
`from tensorquill.integrations.torchtitan import build_trainer` and
`trainer = build_trainer(config, run_id="my-run")`. Call `trainer.train()` and always call
`trainer.close()` in a finally block. Use one model part, BF16 mixed precision, FP32 reductions,
one AdamW with the stock scheduler, no other parallelism beyond FSDP2 sharding,
`training.disable_cuda_graphs=True` and `optim.enable_cuda_graph=False`. A fresh model is required.
Install TorchTitan separately with torch 2.15.0. CPU tests cover the engine lifecycle, folded batches and
the individual compiled RoPE, SwiGLU and cross-entropy functions in a small test model. The diagnostic
runs eagerly after warm-up. Training resumes with the same compiled regions. A separate experimental
two-L40S run with FlashAttention 2 and torch 2.15.0+cu132 exercised BF16 training and synchronous
restore. The two-H100 FlashAttention 3 recipe still needs verification. Other models, attention backends,
parallel layouts, CUDA graphs and whole-block compilation are outside this claim.

The equivalent loop starts after restore with `init(auto_step=False, start_step=N+1, clip_norm=False, mirror_scalars=False)`
on the model, with its optimizer and pinned flushing on CUDA. N is zero on a fresh run. With a batch plan also pass
`completed_updates=N`. Reuse the run ID for a full restore. Capture stays off if a successful load cannot establish full progress. Call `data` per trained microbatch,
`record_grads` before clipping and, when enabled, `record_updates` after AdamW and before scheduling. Record the
whole norm and log the local sum of the normalized backward losses as `train/loss`. End once with `step` using the
completed count, applied rates and group count. Report reduced losses separately with an explicit step and whole=True.
Bracket validation with `phase("eval")` and `not_a_step()`. Use `checkpoint_manifest` for confirmed events. An
asynchronous queue receipt gives no completed save. The optional probe can gather weights and wait for device reads.
It cannot measure the head when chunked loss receives hidden states. The explicit pre-clip gradient read runs on
each update, even when `grads` disables or spaces out automatic reads. Pass `record_folder=True` to include
known checkpoint directories. A latest-checkpoint selector does not expose the chosen folder.

For an automatic update, call `session.record_microbatches(n)` before the optimizer runs. Each call replaces the pending count. Use `None` to fall back to observed batch notes and to clear the rows stated so far. Use 0 for an update known to be empty. If you cannot tell how many microbatches the update held, for example because the optimizer ran its closure again, use `"unknown"`. It covers that one update, even when there are batch notes. For manual updates, pass `microbatches=n` to `session.step`. Leave unknown counts and skip flags unset. For file checkpoints, give `session.checkpoint` the confirmed file as `path=` to retain repeated saves without disclosing the location. To include the parent, pass `folder=` to `session.checkpoint` or `session.checkpoint_manifest`. For a directory, use `session.checkpoint_files(path, record_folder=True)`.

For validation in Lightning, Trainer or OLMo-core, wrap evaluation in `with session.phase("eval"):` and call `session.tick()` once per batch. Use `session.set_phase("checkpoint")` while saving and restore the previous `session.current_phase` afterwards.

## TRL SFTTrainer with LoRA

[Run the offline example](examples/trl_sft_lora.py) from `sdk/`. Keep [framework_check.py](examples/framework_check.py)
beside it for the tiny two-layer Llama, WordLevel tokenizer and conversation dataset. With TensorQuill
and PyTorch installed, install the optional packages once, then run locally without Hub access.

```sh
python -m pip install -c packaging/framework-pins.txt transformers accelerate trl peft datasets
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D=$(mktemp -d)
export TENSORQUILL_DIR="$D/records"
python examples/trl_sft_lora.py --output-dir "$D/first"
python examples/trl_sft_lora.py --output-dir "$D/restarted" --resume-from-checkpoint "$D/first/checkpoint-3"
python -m tensorquill "$D/records/trl-sft-lora.rank0.jsonl"
```

The first command that trains runs one epoch. Eleven conversations give five updates with two
microbatches each and a final update with one. Only the assistant answer and its EOS are targets.
Rank-4 LoRA trains the query and value projections. Trainer evaluates and saves after updates 3 and 6.

The optional restart restores the earlier checkpoint. TensorQuill records one load at step 3 in
a new attempt, then steps 4 and 5. Keep the same run ID and records directory for a restart.
TRL wraps Trainer's checkpoint writer, so this callback cannot confirm the save or write a progress
companion. It uses the restored Trainer count. The example sets `record_folder=True`, which includes
the local load path in the record. Use a fresh directory for each independent run. Add `--no-capture`
to both training commands for a control.

For your own trainer, pass one `tensorquill.integrations.huggingface.TensorQuillCallback` in
`callbacks`. With `batch_stats=True, shift_labels=True, metrics=True`, the recipe counts shifted
targets and keeps `trainer/loss` and `eval/loss` on separate scalar rows. Use
`tensorquill.training_loss(record)` for the backward sum. Trainer's logging filter can leave
`trainer/loss` finite when that sum is NaN or infinite.

Tested in one eager CPU process with FP32, Python 3.12.3, PyTorch 2.15.0, Transformers 5.23.0,
Accelerate 1.16.0, TRL 1.19.0, PEFT 0.22.0, Datasets 5.2.0 and tokenizers 0.23.3.
[The tests](tests/test_trl_sft_lora.py) also check supervised and masked reply endings on BFD-packed
and padding-free collator outputs. The collator drops independent lengths and derives offsets from
positions. Those offsets cannot verify a missing reset. Packed or padding-free training, other
versions and templates, quantization, compilation, distributed training and CUDA remain unverified.

## What is captured

There are two capture modes. `capture="routers"`, the default when `routers` are given, records only MoE router load (`moe`, `moe_stats`, `moe_top_k`) and the learning rate: this is the always-on mode. `capture="full"`, the default for models without routers, adds block activation statistics, gradient norms on every step and a weight check every 50 steps: this is the debugging mode. `layers`, `grads` and `weights` override either mode.

| Model | Always on | With `capture="full"` | With `probe=` |
| --- | --- | --- | --- |
| MoE transformer (`routers=` given) | Per-router expert load, load entropy and diversity, per step; logged scalars; step, loss and optimizer bookkeeping | Block activation statistics, gradient norms per parameter group, weight norms on a schedule | Activation histograms per block; attention logits, entropy and maps per layer |
| Dense transformer | Full capture is the default: block activation statistics, gradient norms, weight norms on a schedule; logged scalars | (the default) | The same probe pass |
| Either, on several ranks | Each rank's own file; the per-rank replica observation when `replica_group=` is given | | |

A record holds the training forwards of its step only. Evaluation statistics are not recorded: the capture hooks leave out a forward when the module they watch is in eval mode and gradients are off, and inside `with session.phase("eval"):` when either one is. Activation checkpointing recomputes forward passes during backward; the hooks skip those recomputations, so each token is counted once.

What a record can hold:

- **`layers`**: mean, standard deviation, absolute maximum and zero fraction of each watched module's output. By default the watched modules are the model's repeated blocks, such as each transformer decoder layer (the items of an outermost `ModuleList` or the values of an outermost `ModuleDict`) and, in a model without repeated blocks, every module that holds parameters of its own while none of its submodules holds any (a leaf module with parameters, or a layer that carries an activation, a dropout or a quantizer holding no parameter); `layers="all"` selects every such module. A layer parametrized through `torch.nn.utils.parametrize` (weight norm, spectral norm, an orthogonal weight, a parametrization of your own) counts the parameters under its `parametrizations` as its own and is now watched as the plain layer would be; before, it was not. Nothing inside `parametrizations` is watched. A module whose other submodules hold parameters is not watched; those submodules are, whatever they output (a weight quantizer holding a learned scale outputs the quantized weight): name the layer in `layers=` to watch its output.
- **`grad_norms`** and **`grad_norm`**: the L2 norm of each parameter's gradient and their total. A gradient that cannot be read is left out on its own and named once under `grads_not_read`.
- **`weight_norms`** and **`weights_unchanged`**: each parameter's L2 norm after the optimizer step, and which parameters' norms are exactly unchanged since the previous check. Checked every 50 steps by default (`weights=N` for every N steps, `weights=False` to turn it off). A weight whose norm cannot be read at a check is left out of both, and that record's `weights_not_read` maps its name to the reason. The other weights keep their norms. A NaN norm is a value and not a refusal. The next check that reads the weight is its new baseline, so neither check says whether it changed, and its `stalled_weights` streak starts again. The evidence names the refused weights under `not_checked`, and `stalled_weights` reads `unavailable`. When you compare two runs with `compare_runs`, its `divergence` compares the first reason each run gave for a weight, not the checks at which the weight was refused. For those, read `weights_not_read` on each record. Older records have no such mapping. They are judged as before and cannot say that a missing weight was refused.
- **`lr`**: each parameter group's learning rate after the step.
- **`microbatches`**: how many microbatches (forwards and backwards) the update covered. Use `session.record_microbatches(n)` for an automatic update or `microbatches=n` on `session.step` or `record_step` for a manual update. Otherwise the count comes from `data()` notes in phase `train` (one per microbatch, including notes from `watch_loader`), so an evaluation's, a warm-up's inside `not_a_step()` and the probe's forwards are not counted. With neither there is no key, which reads unknown, never 1. `session.record_microbatches("unknown")` leaves the key out for the next automatic update even when there are notes. The notes stay in `data` as observations of their own, but they do not settle that update's `grouping` or `units` in a [batch plan](#declared-batch-plan). The update after it is counted as usual. `None` counts the notes again, and 0 is a known empty update. `session.step` and `record_step` do not take `"unknown"`. A stated count takes precedence. If a positive training note count differs, it is recorded beside it as `microbatches_noted`. The evidence's `microbatches` block counts the steps by their count, says where an update covered more than one microbatch that no gradient statistic is recorded for each (`per_microbatch_gradients`), and lists both kinds of disagreement: such steps (`noted_differs`), and steps whose notes of every phase (`data.batches`: an evaluation's note goes on the next update's `data`) differ from both counts or consist entirely of evaluation notes matching the stated count (`batches_differ`). Of what a record holds, a layer's `mean`, `std` and `zero_frac` are the update's last microbatch's and its `abs_max` the largest over all of them; the gradient norms (of the accumulated gradients), `clip_grad_norm`, the router counts and token entropy, and `data` span the update.
- **`step_skipped`** and **`grad_scale`** with `init(..., scaler=)`: whether the loss scaler skipped this optimizer step on Inf or NaN gradients, and the loss scale used. `step_skipped` is also written when `session.step(skipped=)` is given, and a skipped step's `step_skipped_by` says who reported it: `caller`, `scaler`, `both`, or for an optimizer's own flag `optimizer`. On an update the scaler skipped it says `scaler` whatever the flag reads: GradScaler calls the optimizer's `step()` only when it found no Inf or NaN, so the flag is the previous update's, unless the optimizer sets `_step_supports_amp_scaling`, when it is stepped every time with the scaler's `found_inf` and its flag cannot tell a skip of its own from the scaler's. A step whose only verdict is an optimizer's flag, with no loss scaler's and no `skipped=` bool, says so with `step_skipped_from: "optimizer"`: no loss scaler observed it, so a run of such steps reads `loss_scale_trouble` not configured.
- **`clip_grad_norm`**: the total gradient norm before clipping, in any capture mode, when your training clips gradients with `torch.nn.utils.clip_grad_norm_`. Code that computes the norm elsewhere can call `session.record_grad_norm(norm)`, and a clipping function of your own can be watched as torch's is: `marker = session.before_clip(params)` before it runs (`params` a list: a generator is not read, the marker then records nothing and the session says so once) and `marker.record(norm)` after, which records the norm when `params` holds one of the session's trainable parameters, the norm is L2 and `clip_norm` is on, and only once when the function clipped through `torch.nn.utils.clip_grad_norm_`; `record_grad_norm(norm, whole=True)` says the norm was already reduced across the job's ranks, and the record carries `clip_grad_norm_whole: true`, which the evidence of a sharded model calls the job's value, not the rank's slice. Under FSDP2, `clip_grad_norm_` returns the job's total, the same on every rank (a DTensor placed `Replicate`, read with PyTorch 2.11 and 2.15), so it is recorded marked so, as with `whole=True`, when its mesh holds every rank of the job; on a smaller mesh (one pipeline stage's) it is that mesh's total, recorded without the mark; a norm that is a DTensor with a `Partial` placement holds only this rank's addend and is not recorded, with the reason said once. `clip_norm=False` turns the automatic recording off.
- **`moe`**, **`moe_stats`** and **`moe_top_k`**: tokens routed to each expert, plus router entropy, diversity (`exp(H)/N`), and dead-expert count and fraction, for every router you name.
- **`update_rms`** with `init(..., updates=True)`: the RMS of Adam's or AdamW's update to each parameter. An AdamW that skips its update by a factor it decides on the device, OLMo-core's SkipStepAdamW, is read by `SkipStepAdamWReader` (`from tensorquill.readers.olmo_core import SkipStepAdamWReader`, given as `init(..., update_readers={SkipStepAdamW: SkipStepAdamWReader()})`) with the optimizer's own step count; an update it skipped has no size, and the reader hands the optimizer's skip flag to the step, so with the optimizer hooks ending the steps, or a `step()` given no `skipped=`, the record still says the optimizer skipped it (`UpdateReader.skipped`, for a reader of one's own). Each such flag covers its own optimizer's parameters: beside another optimizer that applied its update (an AdamW on other layers), in either stepping order, the step reads skipped by the optimizer with `step_skipped_part: {"skipped": 1, "of": 2}`, as for a scaler that skipped some optimizers, and keeps the other optimizer's sizes; only the skipped one's are left out. A flag given as `step(skipped=)` stays the whole step's verdict, and that step keeps no size. Tested on the CPU only, with OLMo-core 2.6.0 (`VERIFICATION.md`).
- **`scalars`**: values you pass to `session.log`.
- **`attempt`**: when the `tensorquill.init` that wrote the record started, in Unix milliseconds. A job that resumes from an earlier checkpoint under the same run ID writes some step numbers again; the attempt tells the new records from the ones they replace.
- **`schema_version`** and **`ts`**: the record format's version, and when the step ended, in Unix seconds.

Non-finite values are written as the strings `"nan"`, `"inf"` and `"-inf"`, so the file stays standard JSON.

### Packed targets

Keep the original lengths in the order the model consumes each row, after truncation and before the collator discards them. Call once for each training microbatch outside compiled code.

```python
s.data(batch=batch, packed={"lengths": [[3, 2]], "position_policy": "reset", "padding_side": "right"})
```

With five real tokens, `reset` expects position IDs 0, 1, 2, 0, 1. For 0, 1, 2, 3, 4 use `continuous`. Positions alone cannot prove attention isolation. Supply one list of lengths per physical row of the 2-D input tensor, including one row for a flattened batch. Use host lists or tuples of integers. If you retain `seq_lengths` in the batch, omit `lengths`. Alternatively give `offsets=[[0, 3, 5]]` inside the mapping with `offset_source="independent"` only when those offsets were computed independently of the observed positions. They start at the first real token and end after the last one.

Padding is `none` by default. Specify `left` or `right` for padded rows. The check compares the real extent with a supplied boolean or nonnegative integer 2-D attention mask. Zero means pad. Token IDs never decide padding here.

For causal labels, ignore the target at each document start after column zero, including the first real token after left padding. At column 3 this means `labels[0, 3]` must equal `ignore_index` (default −100). For a batch with `shift_labels`, or if you pass already shifted labels with `shift_labels=False`, ignore slot 2 instead. Caller targets can omit the final slot or leave it ignored. A binary `loss_mask` must describe final eligibility with the same alignment. If labels disagree with it, the disputed comparison is unavailable. Other evidence remains usable.

The step stores counts per training note in `data.packed`. The incident names the first affected training microbatch and its all-phase note index, both zero-based. An omitted declaration inside a declared update leaves a gap. Wholly undeclared updates provide no packed checks. Use CPU batches or the session's CUDA device with pinned flushing.

### Declared batch plan

Say what each optimizer update should hold, and `batch_plan_mismatch` compares it with the microbatches your loop trained:

```python
s = tq.init(model, batch_plan={"microbatches": 4, "tail": "flush", "rows": 32, "updates": 10_000})
for batch in s.watch_loader(loader):
    ...
```

Every key is optional but one combination: `tail` is required when `microbatches` is above 1.

| Key | Meaning |
| --- | --- |
| `microbatches` | Training microbatches in one update |
| `tail` | What your loop does with a short last group of a pass: `flush` steps on it, `drop` discards it, `carry` finishes it with the next pass |
| `rows`, `examples` | Physical rows, or original examples, in one full update |
| `updates` | **Attempted** optimizer updates of the whole run, a resume's earlier ones included. A skipped update (a loss scaler's, for example) is an attempted one |
| `scope` | `rank` (default): `rows` and `examples` are each rank's. `job`: they are the sum over all ranks |

The kind has four categories, each judged by itself: `grouping` (microbatches), `units` (rows and examples), `total_updates` and `plan_inconsistent` (the progress restored is already past the plan, or the ranks of one launch declared different plans). One step can have an incident of each.

**What a microbatch holds.** Rows are read from the shape of a two-dimensional `input_ids`. Without one, the number of sample indices stands for the rows only with PyTorch's default collation over a map-style dataset, where one index is one row. With packing, filtering, or a collator of your own, say it: `s.data(batch=batch, batch_units={"rows": 4, "examples": 11})`. A packed or padding-free batch of shape `(1, N)` is one physical row, so declare `rows` in packed rows, or say the rows and examples yourself. Examples are never inferred. Indices are kept as a count of their own, and include the ones a `DistributedSampler` repeats to even out the ranks. Tokens (input, padding and supervised) are added up beside them and compared with nothing.

**A loop that counts its own microbatches.** A loop can give its count to `s.step`, `s.record_step` or `s.record_microbatches` and note no data. To compare `rows` too, call `s.record_batch_rows(batch=batch)` after each backward, on the thread that opened the session. It reads the shape of a two-dimensional `input_ids` and no values. When you train only a part of the batch, or its shape does not show the rows, pass `rows=n`. When you cannot tell, pass neither and the rows are unknown.

The calls are not a count of their own. Their rows are kept only when there are as many calls as the count you gave. If the update also has training notes from `s.data` or a watched loader, only those notes are used. Examples and sample indices are never taken from these calls.

With automatic steps, if you abandon an update after some of these calls, call `s.record_microbatches(None)` before you train the next one. It clears the pending count and the rows stated so far.

**A loop that fetches ahead.** A watched loader notes a batch when it is drawn. If your loop fetches several batches before it trains them, make one `s.loader_pass(loader)` for each pass and note each batch where you train it:

```python
from itertools import islice

p = s.loader_pass(loader)
batches = enumerate(loader)
while True:
    fetched = list(islice(batches, 4))
    for i, batch in fetched:
        model(batch).sum().backward()
        p.data(inputs=batch, batch_index=i)
    if len(fetched) < 4:
        p.exhausted()
    if fetched:
        optimizer.step()
        optimizer.zero_grad()
    if len(fetched) < 4:
        break
```

- `p.data` takes the arguments of `s.data`. The first is the batch's sample indices, which the pass does not read from your sampler. Pass them if you have them.
- `inputs` is always the whole batch the loader gave, never a slice of it. It is read for its shape alone. To count tokens too, pass `batch=batch`. Where the indices stand for the rows, `inputs` that hold another number of samples leave the rows unknown. Only a limited number of items in `inputs` is looked at for this, and a batch that holds more leaves the rows unknown too. A watched loader notes its own batches, so it keeps its counts.
- If you split a batch into several microbatches, note each part where you train it, for example with `p.data(batch_index=i, batch_units={"rows": 2, "pass_end": False})`. Add the part's `examples` if you know them. Pass `"pass_end": True` only with the part you know is the pass's last, or call `p.exhausted()` after that part. A short part does not show that the pass ended. If you train only a part of a batch, state that part in the same way. If you cannot tell its rows and examples, leave them out and pass no `inputs`, `batch` or indices. They are then unknown.
- `batch_index` is the batch's place in the loader you gave to `s.loader_pass`, from 0. If you resume with the full loader and skip batches yourself, count the skipped ones. If the loader is already shortened, as Accelerate's `skip_first_batches` returns it, start again from 0, because its length leaves the skipped batches out.
- What you state in `batch_units` comes before what the loader shows. When you state `rows`, a short batch no longer shows that a stream ran out, so mark the end of the pass with `pass_end` or `p.exhausted()`. A value that cannot be read is warned of once and leaves its unit unknown.
- Call `p.exhausted()` after the pass's last microbatch is noted, or when a later fetch finds nothing. Never call it for a pass you left early.

Batches you fetched and did not train are in no record. Without a plan, `p.data` is `s.data`.

**When a short group is accepted.** Only with `flush`, and only when something shows the pass ended there: the position reached the length of a map-style loader, the watched loader ran out, you called `p.exhausted()` on its loader pass, the Trainer's loader iterator ran out and every batch drawn from it was trained, or you passed `batch_units={"pass_end": True}` with the pass's last microbatch. A loop that leaves early (`break`, `islice`) shows none of these, and neither does closing the session. Such a group is reported as not compared. A short group followed by more of the same pass is a mismatch.

**What a plan does not cover.**

- `drop` accepts a leftover group on the same proof. Whether the loop cleared its gradients is not observed: Trainer versions differ in how they handle a final short fetch on an unsized stream. If the loop carries it into the next pass under a `flush` plan, the next update reads as a mismatch.
- Microbatches trained after the last `step()` are in no record. A loop that never steps on its last leftover shows it only through `updates`, or once another pass begins.
- Updates are counted by step number, and a step done again after a rollback counts once. The updates done before the session are `start_step` or the restored position, unless you pass `completed_updates=`. A loop that calls its first update 1 gives `start_step=1, completed_updates=0`. One that resumes at step 4 after three updates gives `completed_updates=3`. The step numbers stay as they are. Without it, a loop that counts from 1 is recognised only when the run's own first attempt is there.
- Give `completed_updates=` only a count you have checked, 0 included. If you do not know how many updates were attempted before the session, pass `completed_updates="unknown"`. The total is then `unavailable` and is not worked out from the step numbers. `grouping` and `units` are judged as usual, and more recorded updates than the plan has in all are still a mismatch. The record's `batch_plan` then holds `completed_known: false`, with `completed: 0` as a lower bound and not a count. With a number it holds `completed_known: true`, but once the loop rolls back to before the session's first step, a number above 0 is written as `completed_known: false` with `completed: 0` as a lower bound, while a 0 stays known. Without `completed_updates=` the key is absent, and `completed` is `start_step` or the restored position.
- A count you give is visible in a new records file, as `completed` in the record's `batch_plan` and as `batch_plan.updates.before_session` in the evidence. That does not mean the plan matched, and a new file holds no earlier record to confirm the count. The total is compared only when the first recorded step is that count or the next number, or goes on from the last record of an earlier attempt. With `start_step=100, completed_updates=3` in a new file, nothing accounts for the step numbers between, so `total_updates` is `unavailable`.
- A step number that was passed over leaves the total open. The updates that were recorded are still compared.
- A watched loader notes a batch when it is drawn, so it must be the outermost one, which the loop itself draws from. With a prefetcher around it that draws on a thread of its own, the update's microbatches read as unknown. One that draws ahead on the loop's own thread cannot be seen, and its updates can read as mismatches. Use `s.loader_pass(loader)` with either.
- One plan holds one `microbatches` value, so a schedule that changes it during the run reads as a mismatch.
- A streaming loader with several workers gives short batches before its pass ends, at most one from each worker. With PyTorch's default collation such a batch proves that its worker is done, and the update is accepted when the rows it lacks are exactly the ones missing from the plan. With a collator of your own nothing proves it: up to one short update a worker in each pass is reported as not compared, and one more is a mismatch. `drop_last=True` gives no short batches.
- An `optimizer.step()` before the first batch leaves that update as not compared. It may be a fault, or a step that only creates the optimizer's state, as TorchTitan and DeepSpeed take.
- With `scope: "job"` the ranks are joined by the launch that the process group gives them; ranks started without one read as not compared. The launch is read in the background and never waited for, so a job that closes within moments of its first update may read the same. Every rank must train on its own samples. Ranks that read the same ones (tensor or sequence parallel groups) are recognised by their batch hash, and the job's units are then reported as not compared. Use `rank` there. A hash that also includes evaluation batches or discarded leftovers cannot identify the trained samples on its own. Without sample indices there is no hash to tell them by, and the units are not compared either: give a stream `ids=` in `watch_loader`, or hand the indices to `s.data`.
- A job relaunched with another world size is not compared as a whole from there on. A mismatch that the launch before showed stays.

**States.** Under `batch_plan.categories` each category is one of:

- `matched` or `mismatch`: compared.
- `pending`: something still to come can settle it, and `waits_for` says what. The run is not degraded, and the kind is not clear either.
- `unavailable`: it can no longer be compared. A `not_checked` entry says why, and the run is `degraded`.
- `not_declared`: the plan does not state it.

One update too many is reported when it happens. Too few is reported only once the run is known to have ended cleanly at its last recorded step. An exception, a stopped capture, an implicit close at interpreter exit or an end that names a different last step leaves the total unavailable, even if the recorded count equals the target. An observed overrun still stands. Records read without their end marker leave it pending.

A `total_updates` incident whose count is only the least there can have been (a step number before it has no record, or the count before the session was not taken), and a `plan_inconsistent` one whose restored count was not taken, carry `lower_bound: true` and are said as "at least" that many; the key is left out where the count is exact.

`batch_plan.updates` keeps `attempted` apart from what became of the recorded ones: `applied` only where the record says the update was not skipped, then `skipped`, `partly_skipped` and `unknown`. A plan that matches says the attempts were as planned, not that every update was applied.

**What each integration observes.** Examples are never inferred, and no integration can see what your own `training_step` does with its batch.

- **Lightning** gives the count and rows of the batches whose backward completed, under automatic optimization with one optimizer and one backward for each batch. The rows are those of a two-dimensional `input_ids`. When an accumulation is interrupted, the callback clears the rows of the abandoned batches with `session.record_microbatches(None)`, so the next update holds only its own. Nothing shows the end of a pass, so a short last group is not compared. Manual optimization, LBFGS and a strategy that accumulates on its own leave the count and rows unknown. `training_step(self, dataloader_iter)` leaves the rows unknown. If `training_step` cuts or filters its batch, the rows read are still the whole batch's. Note every microbatch of such an update through the callback's session, with `session.data(batch_units={"rows": 2, "examples": 5})` or with `session.data()` to leave its units unknown. Those notes are used in place of the shape. Where the callback counts the batches, an update whose closure runs again stays unknown even with such notes.
- **Hugging Face Trainer** notes each batch it trains through a loader pass. It reads the whole batch that `training_step` is given. A note of your own there would count the batch twice. If your `training_step` trains only a part of the batch, leave `rows` and `examples` out of the plan. The pass is known to end when the loader's iterator ran out and every batch drawn from it was trained, or when the last batch trained has the last place in a map-style loader. A short fetch alone does not show it: an overridden `get_batch_samples` can return fewer batches, and a stop can leave drawn batches untrained.
- **Accelerate** takes the plan on your own session. Watch the loader that `accelerator.prepare` returned, or make one `s.loader_pass(loader)` from it for each pass, and note each microbatch once. Do not watch the loader you gave to `prepare`. The prepared loader fetches one batch ahead, so a batch would be noted before the update that trains it. Rows come from a two-dimensional `input_ids` or from what you state. The sample indices of a prepared loader never stand for rows, so with other inputs the rows are unknown. A bound watch with `count_microbatches=True` gives the count and no rows.
- **OLMo-core** gives the count and rows of each microbatch as its own `TransformerTrainModule.train_batch` splits the batch, after any callback that reshaped it. Another `train_batch`, or a second call in the same step, leaves both unknown. The updates attempted leave out the steps that OLMo-core skips on purpose, and that number is saved with the trainer's state. A checkpoint without it does not say which steps the earlier run skipped, and this trainer's `steps_to_skip` is no evidence of that. The callback then warns, and the total is `unavailable`. A mismatch that the recorded updates prove on their own still stands. If you know the count, pass `completed_updates=`.
- **TorchTitan** gives the number of microbatch groups in each completed update and the updates completed before the session. A folded batch is one line of tokens. Its token totals are recorded, but its rows, examples and sample indices are not observed, and neither is a skipped update or the end of a pass. `rows` and `examples` in the plan read `unavailable`, and a short last group under `flush` is not compared.

**Limits.** Whether a dropped group's gradients were cleared before the next group is not observed. `scope: "job"` needs every rank's records, so one rank's evidence leaves `units` pending. The two-rank check is `examples/batch_plan_check.py`.

### Batches on numerical incidents

For `non_finite`, `grad_spike`, `activation_spike` and `update_spike`, the incident's `batch` describes the **affected update**. It cannot tell you whether a batch or sample caused the incident. A spike confirmed later keeps the batch where it began. Check the recorded `rank`, `attempt` and `step` together, especially after a rollback. `step_skipped` is null when the job did not report it. Shared groups list the available members in `batches_by_rank`. In MCP, select a rank for that member's batch. The representative's measurements still identify their source rank.

- Compare the update's `microbatches` with `train_batches`, the training notes counted by the session and saved as `data.train_batches` on nonempty snapshots. Null means unknown. The original `batch_hash` spans the recorded sample identities in order. With fewer training notes it describes only that subset. Mixed training and evaluation notes or older records without phase evidence withhold identity.
- `references` contains only recorded sample locators. Opt in with `batch_ref=True`, an explicit reference mapping or the loader's `batch_refs=True`. Use privacy-safe identifiers. Each `mb` is the original zero-based note index, including gaps. Its `ref` contains indices or IDs and any retained coordinates. Local evidence can include these identifiers. Commands and webhooks omit the incident's batch.
- Check `incomplete` before relying on the association. `unreadable_evidence` and `invalid_evidence` identify unusable fields. `microbatches_unknown`, `no_batch_notes`, `phase_unknown`, `non_training_notes` and `count_mismatch` describe gaps in the update or its notes. `hash_unavailable` and `references_unavailable` are independent. `references_partial` means only some notes have references. `references_limited` warns that limits may have removed or shortened values. Older or size-limited reports can lack the whole block. Check rank coverage separately. After `capture_stopped`, later steps are unknown.

### Gradients kept outside the parameter

A present `.grad` always wins. When it is absent, TensorQuill checks Megatron-LM's `main_grad` by default and refuses partially reduced buffers. Read after synchronization and before clearing the buffer. To read your own storage, pass reader classes in priority order.

```python
from tensorquill.readers.megatron import MegatronGradientReader

class Buffered:
    name = "buffered"

    def __init__(self, model):
        pass

    def read(self, parameter):
        return getattr(parameter, "buffer_grad", None)

session = tensorquill.init(model, gradient_readers=[Buffered, MegatronGradientReader])
```

Each session constructs its own readers. A list or tuple replaces the defaults. Use `[]` to disable fallback. Return `None` to try the next reader, a dense floating tensor with the weight's local shape and device to supply its gradient, or a reason string to refuse it. Errors and refusals stop the search for that parameter and appear in `grads_not_read`. Keep reader names unique. An optional `begin_read(parameters, *, shard_view)` receives the watched parameters and whether an optimizer sharing their storage has been seen, once per pass that reaches the reader. Use metadata only and never block or fetch device values.

The run manifest lists configured gradient readers under `readers.gradient`. A default reader that recognized the model at startup appears in `capture.reader_matches.gradient`. Buffers added later can still be read. Their discovery leaves both lists unchanged.

## MoE routers

Name each router and its number of experts: `routers={"blocks.3.router": 128}`, or `Router(n_experts, top_k=...)` for a top-k router. Set `top_k` for top-k routers; the detectors need it. A router is read in one of three ways: by default the first integer tensor in its output is taken as the chosen expert indices, or else the top-`top_k` of the first floating-point tensor whose last dimension is `n_experts`; `Router(n_experts, top_k, indices=fn)` takes the indices from `fn(output)`; or name the module inside the router whose output is its logits.

- **Finding routers automatically (opt-in).** `tensorquill.init(model, routers="auto")` looks the model's class up in TensorQuill's router registry: Mixtral, OLMoE, Qwen2-MoE, Qwen3-MoE, DeepSeek-V3 and Granite-MoE, each as `XForCausalLM` or `XModel` from `transformers`. The class must match exactly; a class not in the registry finds no router and says so once.
- **A router that cannot be counted is refused, not guessed.** The session warns once, the record says why under `moe_refused`, and the evidence lists it under `not_checked`, which makes `moe_imbalance` and `starved_experts` `unavailable` and the run `degraded`.
- **When router counts are the routing.** The plain top-k is the model's routing only when the model picks the plain top-k of those same scores. It is not when the model adds a per-expert balancing bias used only for the choice, adds noise to the router logits after the hooked module, or applies a capacity limit after it. Then the counts are wrong, and a healthy model can get `moe_imbalance` with dead experts. For a bias the function can reach, pass `indices=` with a function that applies it; for noise or a capacity limit, name the module whose output holds the chosen experts.
- **A shared expert is not seen.** A shared expert takes every token without passing through the router, so the router hook has nothing to count for it.
- **A router's token entropy.** `init(..., token_entropy=True)` records, for each router whose logits it can read, the mean entropy of its routing over the step's tokens, which `routing_entropy_collapse` is judged from. It is off unless asked for, and its thresholds are first values, not calibrated.

### Adding automatic routers

A plain loop can supply its own exact model and gate classes. Here the model holds the counts directly and the gate returns the chosen IDs and the logits.

```python
import torch
from torch import nn
import tensorquill
from tensorquill import router_registry as registry

class Gate(nn.Linear):
    def forward(self, x):
        logits = super().forward(x)
        return logits.topk(2, dim=-1).indices, logits

class Model(nn.Module):
    experts = 4
    k = 2

    def __init__(self):
        super().__init__()
        self.gate = Gate(8, self.experts)

    def forward(self, x):
        return self.gate(x)

entry = registry.Entry(
    family="example", heads={registry.qualified(Model): ""},
    source=None, n_experts="experts", top_k="k",
    layers=lambda model: [0], layers_from="one gate",
    layouts=[registry.Layout("gate", registry.qualified(Gate), registry.INDICES,
                             checked="Gate.forward above", indices=0, logits=1)],
)
readers = registry.register(entry)
model = Model()
with tensorquill.init(model, routers="auto", router_readers=readers,
                      token_entropy=True, auto_step=False) as session:
    ids, logits = model(torch.randn(16, 8))
    session.step()
```

`register(entry, entries=...)` returns a new tuple. By default it adds to the six shipped families in `registry.ENTRIES`. Pass the previous tuple to add another entry, or use `entries=()` to start from scratch. Each family and each qualified model class must be unique. To replace a family, filter it out of the base tuple before adding its replacement. Pass `router_readers=[]` to disable automatic readers. Manual router maps are independent. The same selection works with `scan`, `Session`, `registry.lookup(cls)`, `registry.is_registered(model)`, `registry.resolve(model)` and the Trainer and Lightning callbacks. The run manifest lists the automatic families considered in `readers.router` and the matching family in `capture.reader_matches.router`, even when the router could not be read.

- `heads` maps each exact class name to its decoder prefix (`""` at the root or e.g. `"model."`). `source` defaults to `"config"`. Use another attribute name to read that object or `None` to read the model. `n_experts` and `top_k` name positive integer attributes on that source. `layers(source)` returns a list of distinct nonnegative indices in order. Keep it read-only and free of device reads. `layers_from` describes its rule.
- List `layouts` in preference order. `path` is relative to the decoder, with `{i}` for the layer index. `router` names the exact gate class (`registry.LINEAR` for `nn.Linear`). `checked` records where the interpretation was verified. For `form=registry.LOGITS`, the module returns the logits tensor directly and an optional `owner` names the exact parent that takes top-k.
- For `form=registry.INDICES`, `indices` and `logits` select distinct zero-based tuple or list positions. Omit `indices` to take the first integer tensor. Omit `logits` if the output has none. The entry's `scoring` selects `"softmax"` (default) or `"sigmoid"` for entropy. A missing or unusable logits tensor leaves valid counts intact.

## Logged scalars

`session.log({"train/loss": loss})` puts values on the step in progress. Call it before `optimizer.step()`, because with automatic step counting the step ends there. A one-element tensor is copied on its device and moved to the CPU with the rest of the step data, so logging a CUDA loss adds no GPU sync. Every incident in the evidence carries the logged values at its step.

- **After a step ends.** Call `session.log_after_step({"eval/loss": loss})` before the next step ends. It replaces matching values on the newest buffered step in any phase. Use `add=True` to add a second optimizer's loss to the first. After a flush, the supplied values alone go on a scalar-only record at the last completed step. Before the first step they go on a scalar-only record at `start_step`. A disabled session ignores the call.
- **Scalar-only records.** `session.log({...}, step=N)` writes a record of its own for a value logged outside a step, such as an evaluation. No detector judges them, and none is a step. `step=N, whole=True` says the values were already reduced across ranks and are the job's, the same on every rank (`"whole": true` on the record); without it a value says nothing either way. Another thread may call it, as a trainer's bookkeeping thread does.
- **Scalars mirrored from W&B and MLflow.** A script that logs its loss to W&B or MLflow and never calls `session.log` still gets that loss on TensorQuill's records (`mirror_scalars=True` by default). Only a tracker already imported when `tensorquill.init` runs is wrapped, and TensorQuill never imports one. The tracker's own call is untouched, and a key the step already holds from `session.log` is not replaced by a mirrored value.

## Reading a run

```sh
python -m tensorquill tensorquill-out                           # the run written to last; rank 0, or --rank N
python -m tensorquill run.rank0.jsonl --watch                   # read again as the file grows
python -m tensorquill runs tensorquill-out --project granite    # every run in the folder
python -m tensorquill compare baseline after-the-fix --source tensorquill-out
python -m tensorquill <store>/runs/<run_id> --rank all --watch  # every rank of a run in a server's store
python -m tensorquill tensorquill-out --rank all                 # every rank of the run written to last in a shared folder
python -m tensorquill run.rank0.jsonl --guidance                # the full guidance of every incident after the summary
```

The command prints the incidents and writes `<input>.evidence.json`. From Python, `tensorquill.build_evidence`, `load_records`, `incident_summary`, `list_runs` and `compare_runs` do the same work. A local file is judged in the reading process; a server's store is judged by the judge that `python -m tensorquill serve` runs, and its readers take the incidents from the server's reports. Both go through one detector engine, so they give the same evidence on the same records.

**Guidance.** Under each incident of the summary the command prints one line, `Next check:`, with one inspection to make before anything is changed. It is a next check, never a cause: it names what to read first, and it does not say why the incident happened. `--guidance` prints, after the summary, the full guidance of every incident, each under its own heading: what was observed with the field each value comes from, the supporting measurements, where and when, the coverage limits (the proven tier of the kind's rule, what was not checked and why, missing and stopped ranks), possible explanations under the sentence that says they are hypotheses and not established causes, the next check with what to inspect, what cannot be concluded, and what the evidence lacks. An incident of a kind this version does not know is shown with its own fields and no explanation. Incidents that one rank recorded on the same update stay separate; each names the others (`co_occurring_at_step`) and says how their batches compare: the same verified whole-update batch, verified batches that differ, or a batch identity that is unavailable or unverified on a member, in which case whether they share a batch cannot be determined. No incident is given another's batch. In the `Next check:` lines and in the lines that `--guidance` prints, the run's names, references, labels and reasons are cleaned value by value: each passes the shared sanitizer of run labels whole before it is printed on one line and cut to its limit. The summary lines above them and the `Run state:` line pass the text cleaner that the MCP server uses before the one-line formatting, with no cut: a name or path that is private reads as the sanitizer's mark (`<redacted:private_path>`), a string that holds a credential is replaced whole (`<redacted:credential>`), a URL loses its query, and a sentence is kept up to its first private path, which reads as the mark with the rest of the sentence. The paths the command was called with (the input, `-o`, `--traincheck` and `--flight-recorder`) are shown where one stands whole, as typed, made absolute or with its links followed; a path under one of them is not one of them. `tensorquill.incident_summary` returns its lines cleaned the same way and keeps no path, since none was typed. A line with nothing to replace is printed as before. The evidence file keeps what the run wrote. Guidance is read from the evidence when the command prints: `<input>.evidence.json` is the same with and without `--guidance` and holds none of it, and `tensorquill.incident_summary` returns the summary without these lines. The option works with `--watch` and `--rank all`.

**Comparing setup.** The compare command writes `compare.json`. The Python call returns the same comparison without writing a file.

```python
import tensorquill as tq

setup = tq.compare_runs("baseline", "after-the-fix", source="tensorquill-out")["setup"]
for label, facts in setup["provenance"].items():
    print(label, facts["versions"]["python_version"], facts["datasets"])
print(setup["differs"], setup["not_comparable"])
```

Each run has a versioned setup summary. A fact gives its source, scope and observation time. Its state is `observed`, `declared`, `unavailable` or `redacted`. A missing manifest leaves gaps even on a machine that has Python, PyTorch and a Git checkout. To include a revision or seed, pass it in `config` when starting the run. Keep private information out of configuration and labels. The filters can miss secrets.

- The comparison uses the latest recorded setup. Earlier hardware and version snapshots show changes without assigning them invented attempt IDs. A local sidecar records numerical settings at startup. Complete replica observations show settings at specific steps. The summary keeps both sources when available and marks a sampled history with `history_incomplete`. A failed read leaves a gap for that setting. A store can lack those settings even with every step present.
- Dataset observations retain their rank, attempt and first and last recorded steps. Comparisons align attempts by first appearance within each rank. Seeing a revision at step 12,480 says nothing about what was in use before it.
- A checkpoint's `saved_after_step` can precede the step that logged it. A load at the end of training can also record its own `after_step`. Comparison opens no checkpoint folders. Batch plans and loss weighting come from recorded declarations.
- Missing facts and hidden paths have no comparable value. For an oversized configuration value with a complete fingerprint, the comparison uses its type, length and SHA-256 digest. The omissions list also covers incomplete fingerprints and bounded histories. Use the original records for omitted events.
- A store comparison uses current server judgments and normally opens the step records for setup history and divergence. A stopped rank can supply its judged prefix. Its later coverage stays unknown. `read_parts=False` leaves stored parts closed. MCP uses this setting and may omit the detailed setup to fit a reply. The comparison still gives reasons for unavailable rank settings.

**Run state.** Every evidence file carries `run_state`; the worst reason wins, and each reason is listed with a stable `code`:

- `healthy`: every expected source is current and no incident is listed.
- `degraded`: a kind is unavailable (anything in `not_checked`).
- `unknown`: required evidence is stale or missing.
- `unhealthy`: an invariant or anomaly is listed.

**Classes.** Every incident carries a `class`:

- `invariant`: should never happen, such as `non_finite` or `replica_drift`.
- `anomaly`: judged against the run's own baseline, such as update and activation spikes, drift, collapse or attention.
- `observation`: context that claims no failure. Observations are listed and never make the run state worse.

**What was checked.** Every evidence file gives each of the 44 kinds one of three values, under `kind_checks`, so "no incidents" is never read as "nothing wrong":

| Value | Meaning | Run state |
| --- | --- | --- |
| `checked` | Records carried what the kind is judged from, and its rule ran over them. For a kind read from a file (the server's status, Flight Recorder dumps, TrainCheck's results), the file was given and read | Unchanged |
| `not_configured` | The capture was never set up to provide it: no record carries the input, or the file was not given | Unchanged |
| `unavailable` | It was asked for and could not be judged: a `not_checked` entry names the kind, or a server stores the run and its progress status is missing | `degraded` |

Each kind also says whether its rule has had enough history: `records`, `records_needed` and `enough_history`. The summary carries the count, in a line such as `3 of 44 kinds checked, 41 not configured`, with the unavailable kinds by name when there are any.

### A single-run report

`tensorquill report <evidence file>` (or `python -m tensorquill report ...`) turns a saved evidence file, as `tensorquill <records>` writes it, into a sealed report: `<run_id>.report.json` and its Markdown account `<run_id>.report.md`, in the working folder. `--format json` or `--format md` writes one of the two. `-o PREFIX` writes `PREFIX.report.json` and `PREFIX.report.md`; `-o NAME.report.json` (or `.report.md`) names the pair by one of its files, and with `--format` of the other kind is refused; `-o FOLDER` puts the pair in an existing folder. A report that already exists is replaced only with `--overwrite`.

The command never writes inside a server's store, never over a records, sidecar, manifest or store file (`.jsonl`, `.jsonl.gz`, `.parquet`, `.run.json`, `.settings.json`, `.end.json`, `.stop.json`, `.beat.json`, `.offset`, `.evidence.json`, `.evidence.compact.json`, `.rrd`, `run.json`, `watchdog.json`, `incidents.json`, `attempts.json`, `store.json`, the catalog's files), and never over the files it reads, through a link or another spelling of their path. Each is refused with status 2 before anything is written. A store is known by the server's own files in its own nesting, at the destination's folder or any folder above it, links resolved: a root (`store.json` with `last-start.json` or `ingest.lock`), a run folder (in a folder named `runs`, holding `watchdog.json` or a `rank=<N>` entry), a `rank=<N>` folder holding an `attempt=<N>` entry, an `attempt=<N>` folder in a `rank=<N>` folder, or a folder holding the server's catalog (`catalog-<store id>-v<N>.sqlite3` and its companions). A name alone marks nothing: a folder named `rank=16`, or one holding `part-0.parquet` or `catalog.sqlite`, takes a report. Names are compared without regard to case. A folder above that cannot be listed is asked by name for `store.json`, `last-start.json`, `ingest.lock` and `watchdog.json` alone, and when even that fails the destination is refused as a folder that could not be examined; a link that loops is refused too. `-o FOLDER/` naming a folder that does not exist is refused. The evidence command's output goes through the same check, its default and `-o` alike, also with `--watch`, `--compact` and `--rank all`: since this version it is not written inside a server's store (as it was from a store's folder as the working folder, or beside an input that is a file of a store) nor over a records, sidecar, manifest or store file (as `-o` allowed), and is refused with status 2 instead; pass `-o` with a path outside the store. It may still name an evidence file of its own (`.evidence.json` or `.evidence.compact.json`, with `--compact` or without), and makes a folder that is not there. Reading a store's files is unchanged.

The JSON file is replaced first and the Markdown second, each through a scratch file of its own, and the pair is then read back. The two replacements are not one atomic act: a failure or an interruption between them leaves the new JSON beside the old Markdown, and the command says which file was replaced and which was not (status 1 on a failed write; when it is interrupted, also just after the first replacement, it says the same and ends as an interrupted command does, with status 130 from a shell); when the pair does not read back as written, it says which file and that both were replaced (status 1). A file made at a destination between its check and its replacement is replaced, with `--overwrite` or without. To tell whether a pair is one report, compare the Markdown's header (`Snapshot ID`, `JSON SHA-256`) with `snapshot.snapshot_id` and `snapshot.snapshot_sha256` in the JSON. To check the JSON itself, take out those two keys, write the rest with `json.dumps(report, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)`, encode it as UTF-8 and compare its SHA-256 with `snapshot_sha256`; a JSON text that holds a key twice in one object is not a report. A Markdown copy whose line ends became CRLF is the same report.

When the evidence or its manifest (`<run_id>.run.json` beside it) changes while it is read, the command reads both again once; when one changes again, the report says so (`snapshot.concurrent_modification_detected`, with the files' names in `snapshot.changed_sources`) and the command warns.

`tensorquill report <run_id>.rank<N>.jsonl` (or `.jsonl.gz`) reports one rank's records file, offline, with no optional package: a path with either ending is always read as records, also when it holds a single record. The file is judged as `tensorquill <records>` judges it, by the Python detectors with the default thresholds (`--flight-recorder DIR`, `--flight-recorder-prefix` and `--traincheck PATH` add those sources, as they do there; `--rank N` picks one rank of a file that holds several). The report (`snapshot.source_kind` `rank_file`) is that rank's alone: it carries `scope.single_rank_disclaimer` unless the run's manifest says one rank and no other rank's file lies beside it, and its default name is the run's, `<run_id>.report.json`, so a second rank's report of the same run needs `--overwrite` or `-o`. `attempts` lists each attempt in the order it first appears in the file, with its first and last training step as written; an attempt a later one rolled back reads `superseded_from_step`, the step from which it was replaced, and `superseded_rows`, the training rows it wrote at or after that step (rows, not steps: a step written twice there counts twice; the evidence's own `superseded_rows` counts another thing, the rows of an older attempt written after a newer attempt's first row, and the report does not carry it). `resume_source` and `resumed_from_saved_after_step` say what an attempt's own records hold of its resume; an attempt after the first that recorded none reads `resume_source` `not_recorded`. Each incident names its attempt by the judge's rule: the attempt that the change it lists at its own step names (a checkpoint load in a stretch a later attempt rolled back keeps the attempt that recorded it), for a `repeated_steps` incident the attempt that first wrote its step again, as the incident names it, and otherwise the attempt whose records hold its step. An incident that names its attempt carries `occurrences`, the training rows of its rank, attempt and step: more than one means the step was written more than once in its attempt and the finding is of one of those writes, which is not said, but for a `repeated_steps` incident, whose finding is those writes; an incident without `occurrences` was not counted. `progress.stored_place` and `judged_place` are the newest attempt and its last training step; a row logged with `session.log(..., step=...)` never moves them. Every such row is listed under `checkpoints_and_evaluations.evaluations` (its names, not its values), attached to no checkpoint; the Markdown groups them by attempt, names, whether a later attempt rolled them back (`superseded`) and association. `learning_and_numerics.last_probe` is the newest probe of the attempts that count, at its own step, with how many steps it is behind; when every probe was rolled back it is null and `last_probe_rolled_back` gives the step and attempt of the newest of them. For either input, sections 5 to 8 carry, equal to the evidence, each block it holds: the training loss, skipped updates, the gradient, update, weight, head and attention trends, weight jumps, expert load, replicas, activations across ranks, batch plan, loss weighting, microbatches, slices, memory, watchdog, Flight Recorder, TrainCheck, checkpoint tensors, resume configuration and resume position (the Markdown shows each in short and says when the rest is in the JSON). A block the evidence judged from the records does not give is listed under `not_in_judged_evidence` (the records may still hold its fields: a trend needs more steps than a short file has), and the watchdog, Flight Recorder and TrainCheck blocks, which no records file holds, under `performance_and_system.not_from_records`. A `--rank` the file does not hold is refused as `tensorquill <records> --rank N` refuses it, and with a saved evidence file `--rank`, `--flight-recorder`, `--flight-recorder-prefix` and `--traincheck` are refused. A file with no training row reads freshness not current, and says why. Another process's file for the same run and rank beside it is reported under `scope.writers`, not refused. The file, the other writers' files, its end marker, stop notice, manifest and rank settings are stamped around the reading, read again once, and named in `changed_sources` when they keep changing.

## Incident kinds

The table is the code's own (`tensorquill.evidence.INCIDENT_CLASSES`, `KIND_INPUTS`, `RECORDS_NEEDED`): each kind, its class, what a record must carry for it to be judged, and the fewest records its rule needs. A kind read from a file, or compared across ranks, has no count.

| Kind | Class | Judged from | Records needed |
| --- | --- | --- | ---: |
| `moe_imbalance` | anomaly | moe: a router's expert counts | 11 |
| `starved_experts` | anomaly | moe: a router's expert counts | 50 |
| `grad_spike` | observation | grad_norm or clip_grad_norm | 13 |
| `update_spike` | anomaly | update_rms with grad_norm or clip_grad_norm (updates=True) | 102 |
| `stalled_weights` | invariant | weights_unchanged with grad_norms (full capture) | 3 |
| `repeated_steps` | invariant | step records | 1 |
| `loss_scale_trouble` | invariant | step_skipped (scaler=) | 10 |
| `resume_lr_change` | observation | lr | 1 |
| `resume_data_mismatch` | observation | data with a batch hash (session.watch_loader; ids= for an IterableDataset) | 1 |
| `resume_incomplete` | observation | checkpoint, or grad_scale (scaler=) | 1 |
| `data_stalled` | invariant | data (session.watch_loader) | 4 |
| `epoch_order_repeated` | invariant | data with a batch hash (session.watch_loader; ids= for an IterableDataset) | 4 |
| `loss_mask_empty` | invariant | data with token and loss-mask counts (batch_stats=True) | 1 |
| `resume_config_mismatch` | observation | a checkpoint load recorded with resume_config= (its saved and current configuration) | 1 |
| `frozen_weights_changed` | invariant | frozen_weights (frozen_check=) | 2 |
| `packed_position_mismatch` | invariant | declared packed positions | 1 |
| `packed_first_token_supervised` | invariant | declared packed first-token targets | 1 |
| `packed_padding_supervised` | invariant | declared packed padding targets | 1 |
| `reply_terminator_masked` | invariant | data with reply-ending counts (reply_endings=) | 1 |
| `duplicate_batches` | invariant | data (session.watch_loader) on every judged rank, at least two ranks, and the server's progress status (watchdog.json) |  |
| `activation_spike` | anomaly | layers (full capture) | 11 |
| `activation_drift` | anomaly | layers (full capture) | 110 |
| `dead_activations` | anomaly | layers (full capture) | 60 |
| `attention_collapse` | anomaly | probe with attention (probe=) | 4 |
| `attention_uniform` | anomaly | probe with attention (probe=) | 4 |
| `attention_logit_growth` | anomaly | probe with attention (probe=) | 4 |
| `loss_weighting_mismatch` | invariant | declared loss weighting and independent sums and target counts | 1 |
| `batch_plan_mismatch` | invariant | a batch plan (batch_plan=) and the training batches noted | 1 |
| `non_finite` | invariant | layers, grad_norm, clip_grad_norm, grad_norms or an identified training_loss | 1 |
| `replica_drift` | invariant | replica_spread (replica_group=) | 1 |
| `memory_growth` | observation | system.cuda (system=True) | 6 |
| `memory_pressure` | observation | system.cuda (system=True) | 1 |
| `allocator_retries` | observation | system.cuda (system=True) | 1 |
| `hardware_errors` | invariant | system.nvml (system=True) | 2 |
| `gpu_throttled` | observation | system.nvml (system=True) | 1 |
| `input_starvation` | observation | data_wait with step_time (data_wait=True) | 21 |
| `memory_imbalance` | observation | system.cuda (system=True) on every judged rank, and at least two ranks |  |
| `job_stalled` | observation | the server's progress status (watchdog.json) |  |
| `rank_silent` | observation | the server's progress status (watchdog.json) |  |
| `collective_hang` | invariant | PyTorch Flight Recorder dumps (--flight-recorder) |  |
| `collective_desync` | invariant | PyTorch Flight Recorder dumps (--flight-recorder) |  |
| `traincheck_violation` | invariant | TrainCheck's results (--traincheck) |  |
| `routing_entropy_collapse` | anomaly | token_entropy (token_entropy=True on a router read from its logits) | 13 |
| `replica_activation_mismatch` | invariant | replica_probe (replica_probe=True, with probe= and replica_group=) on every judged rank, and at least two ranks |  |

The detectors' thresholds are untuned first values. `tensorquill.kind_support` says for each kind how its rule has been proven (on a GPU run, on CPU only, or not yet tried on a planted failure), and each incident of a report carries that as `proven`.

### Detector thresholds

The detectors take six options: `build_evidence`'s keyword arguments, a flag each on the command line, and one JSON object, `--thresholds`, for the judge of `serve`:

```sh
python -m tensorquill run.rank0.jsonl --overload-threshold 0.5 --starve-window 20
python -m tensorquill serve --listen 127.0.0.1:50051 --store ./store --thresholds '{"overload_threshold": 0.5, "starve_window": 20}'
```

| Key | Default | What it sets |
| --- | --- | --- |
| `overload_threshold` | `0.35` | The base assignment-share threshold for top-1 and top-2 routers |
| `drift_tolerance` | `1e-6` | The relative spread between replicas above which a parameter has drifted |
| `starve_window` | `50` | How many samples of a router the starved check sums over |
| `starve_ratio` | `0.1` | An expert is starved below this fraction of an even share of that window |
| `update_window` | `100` | How many of the last step-to-step changes of the update size, flagged ones left out, make the baseline of `update_spike` |
| `below_precision` | `"shown"` | What a stall of a weight held as a 16-bit float is: `"shown"` lists it under `kind_checks.stalled_weights.below_precision` and raises nothing, `"incident"` makes it a `stalled_weights` incident as before the option (see "Weights held as 16-bit floats") |

A key left out keeps its default. Only these six are options. Every report says what was applied, a reader of a server's report takes the thresholds the server applied, and whenever a threshold that was applied is not the default the summary says so.

## Streaming to an ingest server

The local `.jsonl` file is always written and stays the source of truth. Streaming is off unless you set an endpoint:

```python
session = tensorquill.init(model, routers=..., endpoint="grpc://127.0.0.1:50051")  # or TENSORQUILL_ENDPOINT
```

- **It does not touch the training thread.** A daemon thread reads complete lines from the file and sends them over Arrow Flight. A line the writer has not finished is never sent.
- **A server that is down, slow or full only delays the stream.** The sender keeps no backlog in memory: it sleeps (100 ms doubling to 30 s) and reads the file again from `<run_id>.rank<rank>.offset`.
- **Resending is harmless.** The server drops rows whose step is not above the last one it kept for that `(run_id, rank, attempt)`.
- **`session.close()` waits up to 5 seconds** for the server to store what is left, and otherwise prints the local path.
- **Errors in the setup raise at `init`:** an endpoint that is not `grpc://` or `grpcs://`, an unreadable `TENSORQUILL_TLS_CA` file under `grpcs://`, or `endpoint=` with a sink that has no file.
- **A run resumed from an earlier step under the same run ID** is a new attempt, kept in its own `attempt=` directory.

**Reading a folder instead of streaming.** A server can read the records folder itself, with no `endpoint=` in the training job: `tensorquill-server --records tensorquill-out/` stores what the sender would send and judges each rank's liveness from the beat file the session keeps beside its records. A folder read and a live stream cannot feed one server in this version.

### Serving a store with the detectors

The server judges nothing itself. One command serves a store with the detectors:

```sh
python -m tensorquill serve --records tensorquill-out --store ./store       # a folder of rank files
python -m tensorquill serve --listen 127.0.0.1:50051 --store ./store        # live streams (endpoint=)
```

`serve` takes `tensorquill-server`'s own flags and starts it as a child, once it reports protocol 8, with `--http-listen 127.0.0.1:50052` unless you give an address. In the command's own process the judge looks at the store every `--judge-interval` seconds (2 by default): it reads each rank's parts it has not read, judges them, and hands the server each rank's report and each run's cross-rank object. The server stays the store's only writer. Add `--ui` for the web page ([server/README.md](../server/README.md), "The page"). The binary `serve` starts is looked for in `TENSORQUILL_SERVER_BIN`, then beside the Python that is running, then on `PATH`. With a binary of another protocol `serve` stops before it starts anything, with exit status 2. A server started on its own judges nothing: each rank reads unknown, with a reason that says no judge has reported for it.

**The senders' token.** `serve` gives its server a fresh senders' token when its Flight listener is on loopback and no token is given: not when `TENSORQUILL_TOKEN` holds one, not with `--allow-unauthenticated`, and not with `--records`, which has no Flight listener. So the server refuses a stream or a heartbeat without it, on loopback too. The token is written to `$XDG_STATE_HOME/tensorquill/serve/serve-<port>.token` (`~/.local/state/tensorquill/serve/...` without `XDG_STATE_HOME`), made with mode 0600, and `serve` says where in one line; the token itself is never printed. A sender given no token, with `TENSORQUILL_TOKEN` unset, reads that file when the endpoint's host is loopback; a sender on another host needs `TENSORQUILL_TOKEN` set to it.

Without TLS, the sender's token travels in cleartext. Give the server `--tls-cert` and `--tls-key` and use `grpcs://`. Set `TENSORQUILL_TLS_CA` to the sender's CA file. On a shared machine, any local user can send records to a loopback listener that accepts unauthenticated connections.

### What the server proves about an upload

Every record a sender sends is stored, or proven an identical replay of one stored; a record that is missing, conflicting or cannot be proven stays visible, in the store's ledger, across restarts of the server. Each acknowledgement carries `verdicts`, a count of each kind for the records it covers: `stored`, `replayed`, `conflict`, `gap`, `late`, `unproven` and `dropped` ([server/README.md](../server/README.md), "The ledger"). `sender.verdicts` counts every kind this sender was answered.

### Sending a run later

When compute nodes have no outbound network, a machine is air-gapped, or a job was preempted, the run's files in `tensorquill-out/` are complete and nothing reached the server. Send them afterwards:

```sh
TENSORQUILL_TOKEN=... python -m tensorquill send tensorquill-out --endpoint grpcs://host:port
```

It takes records files or folders of them, and `--run-id` narrows a folder to some runs. Each file resumes from its saved offset when the store ID and the file's byte checks still match. This works with older offsets that lack the list of sessions. Exit code 0 means every file was confirmed whole by the server or rests on its saved offset. The run's manifest (`run.json`) is not sent.

On resume the sender may read the local file up to the saved offset in bounded batches to check which sessions are still present. It sends session IDs for the server to check against its receipts. It does not upload those records again.

Upgrade the server first, then the SDK. Use matching releases before uploading history alongside a live trainer. Together they keep the file's sessions in order across batches and prevent an archived end from closing the live session. An older protocol 8 server can accept and resume the upload yet ignore the optional replay metadata and choose the wrong session after a clock rollback or a file replacement.

### A quiet stream and proxies

A sender with nothing to send keeps its stream alive at an interval (`TENSORQUILL_KEEPALIVE_SECONDS`, 15 s by default), so a proxy's idle timers must be above it. The sender and the heartbeat are gRPC clients and take an HTTP proxy from the environment as gRPC does, for an endpoint that is not loopback.

### An output folder that cannot be written

When `init`'s default records file in the working folder cannot be made or opened at the start of a run, `init` writes the same file under `<temporary folder>/tensorquill-out/` and says so. A temporary folder is usually removed with the job. `python -m tensorquill runs`, `compare` and `send` look in `tensorquill-out` in the working folder unless given a path, so name the folder of a run that fell back. If the fall back cannot be written either, capture stops with one warning and training goes on.

## Hangs and liveness

**A local run with no server cannot detect a hang at all.** A capture that only writes its `.jsonl` file has nothing watching it. A server watches each run for ranks that stop making progress, using only what it receives, so it works when the training process is hung: `rank_silent` and `job_stalled` are its kinds ([server/README.md](../server/README.md), "Rank states").

- **Evaluation and checkpoints are not hangs.** With `endpoint=`, a thread of its own sends the server a heartbeat every 15 seconds (`init(heartbeat_seconds=...)`) naming the rank's phase. A value that is no number of seconds, or is under 0.01, is said in a warning and 15 is used. Mark a stretch that is not training with `with session.phase("eval"):`. A change of phase is told at once by a heartbeat of its own, however recently the last one went, and naming the phase the session is already in sends nothing. A loop that changes phase every step therefore sends about one request per change. `session.current_phase` reads the phase the session is in: what `session.set_phase(...)` or the innermost `phase(...)` still open set, `"train"` at first; an integration saves it before an evaluation and sets it back after.
- **Where a silent rank is stuck.** When a rank's work counter (steps plus `session.tick()`) has not moved for 60 seconds (`init(stack_seconds=...)`), each heartbeat also carries where the process's Python threads are. They are the threads of the rank's own process: a data-loader worker or a checkpoint writer runs in a process of its own.
- **Closed or stopped.** When `session.close()` (or the end of `with session:`) has closed the local file, it leaves `<name>.end.json` beside `<name>.jsonl`. A script that ends without `session.close()` is closed when the interpreter exits. Nothing runs on SIGKILL, on `os._exit`, or on a SIGTERM with no handler; TensorQuill installs no signal handler. A rank that torchrun stops because another rank failed gets SIGTERM, so it loses its newest step and leaves no marker. A session whose capture stopped writes no `.end.json`: it writes `<name>.stop.json` instead, so the file reads `capture_stopped`, not closed. A rank whose capture stopped is judged on its stored steps, keeps its incidents and counts as unknown from the stop on. `session.closed` reads whether the session has been closed; a session whose capture stopped stays open until `close()`, so it reads False. A `close()` made on another thread while the training thread is ending a step returns at once, with `closed` True, and leaves the training thread to take back an unfinished step with a warning. A background thread then finishes the close so the optimizer never waits for the writer. A subsequent `close()` outside the step waits for that close to finish within the usual bound. A `flush()` requested on another thread during a step’s end also returns at once and leaves the session open. The training thread records the step and then flushes. A close requested at the same time includes that flush. A step that ends during a close or flush on another thread waits up to 10 s. After a close it records nothing. After a flush it records the step. If the wait times out, training continues and the other thread stops capture with a warning once it has queued the completed records. No later step gets the unfinished step’s values.
- **The beat file.** Every session whose sink has a records file keeps `<name>.beat.json` beside it, with or without `endpoint=`, which a server reading the folder judges liveness from.
- **When a multi-GPU job hangs**, PyTorch's Flight Recorder already knows which collective is stuck; TensorQuill reads its dumps instead of tracing collectives. Enable the dumps (`TORCH_FR_BUFFER_SIZE`, `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_NCCL_ENABLE_MONITORING=1`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`) and give the folder with `--flight-recorder` (PyTorch 2.10 or later): the first stuck or mismatched collective becomes a `collective_hang` or `collective_desync` incident. The rank that reports a timeout is often a victim, not the cause. The dumps are pickles, so read only dumps your own job wrote.
- **TrainCheck** (a separate tool that checks a run against invariants inferred from a clean reference run) is read, not embedded: `--traincheck` takes its results, and its violated invariants become one `traincheck_violation` incident.

## Several ranks

Every rank writes its own file, and each rank is judged on its own. `--rank all` on a run folder in a server's store, or on a folder every rank writes to ("A job on several nodes" below), gives one evidence file for every rank, with identical incidents grouped across ranks and ranks whose report is not current listed as unknown. `nn.DataParallel` is not supported: use one process a GPU (DDP, FSDP).

- **Replica drift.** With `replica_group=`, each rank records its own observation of the compared parameters on each scheduled step (`replica_every`, 50 by default). It is not a collective: a reader that has every rank's records pairs the observations and raises `replica_drift`. It is a screening check: a parameter's float64 norm and sum miss changes that keep both. Under FSDP full shard or ZeRO stage 3 no parameter is held twice, so there is nothing to compare, and a fault every rank shares cannot be seen. For tensor parallelism, say which parameters are replicas with `replica_params=`.
- **Cross-rank activation compare.** With `probe=`, a replica group and `replica_probe=True`, each rank signs the probe's block outputs, and the judge compares them and raises `replica_activation_mismatch` where the same probe input, with parameters and buffers that hash equal, gave different outputs. Only steps where the compared ranks ran their probe on the CPU can raise; steps on a GPU are kept as evidence only. Under DDP, a model with BatchNorm running statistics cannot be compared by this check.
- **Across ranks.** `duplicate_batches` (two ranks drew the same batch) and `memory_imbalance` compare ranks, which one rank's evidence cannot.
- **Whole-parameter norms of a sharded model.** Under FSDP2 (`fully_shard`, a hybrid mesh too) a rank's gradient and weight norms are over its slice of each sharded parameter, and its total gradient norm over its slices, not the whole model's. Each rank labels its slices on the first record of an attempt (`slices`: each parameter's slice and whole element counts, the ranks whose slices make the whole, and the writer's own rank in the process group), and its evidence says its norms are slices; records whose rank is not the one their label names (a node's local rank taken as the rank) are refused by name in that start (`rank_not_global`), never combined; the detectors still judge each rank on its own slices. Combined by the root of the sum of the squares over one replica group's slices, never summed over replicas, an empty slice counting 0, are each sharded parameter's gradient norm, its weight norm where every rank of the group ran the weight check, and the group's total gradient norm (with each unsharded parameter once). The judge puts the newest step every rank of a group wrote under the status's `replica.whole_norms`; `--rank all` prints it and writes it in its evidence file, and MCP `get_all_ranks_status` gives it. Every step's values come from `tensorquill.evidence.whole_norms(run_folder)` (or `whole_series` on records you hold) and MCP `get_series` with `whole: true`. No whole value is made from fewer ranks than the label names: a rank with no records, whose capture stopped, that has not written the step yet, or from another start (slices are paired by launch, never across a restart) is named with why under the block's `not_checked`, as are a parameter some rank recorded no norm for and a total a rank wrote without its parameters' norms. FSDP1's flattened parameters, a `Partial` placement and records written before the label are not combined, with the reason. Tested on CPU only (Gloo, two FSDP2 ranks and a four-rank hybrid mesh against one process); not yet run on GPUs.

### A job on several nodes

Initialise the process group before `tensorquill.init`, whose rank is the one written (without one, the launcher's global rank is read: `RANK`, `SLURM_PROCID` in an srun step, `OMPI_COMM_WORLD_RANK` or `PMI_RANK`; `LOCAL_RANK` is a node's own count, and a rank read from it alone is warned about), and call `init` on every rank without a run ID of its own: rank 0's reaches the others through the process group's store. A rank that cannot reach the store at `init` writes under a run ID of its own, with one warning, and the readers name it and never combine it. Then either:

- **Every rank sends to one server.** Each node writes to a folder of its own and sends with `endpoint=` (or `TENSORQUILL_ENDPOINT`) to one `python -m tensorquill serve --listen ...`. `--rank all` on the store's run folder gives the whole values; a rank whose sender was down is named, and `python -m tensorquill send <its folder> --endpoint ...` sends it later.
- **Every rank writes to one folder all nodes share.** Set `TENSORQUILL_DIR` to it on every node. `python -m tensorquill <folder> --rank all` (with `--watch` to follow it), `all_ranks_evidence(folder)`, `watch(folder, rank="all")` and MCP `get_all_ranks_status` read the run written to last there, judge each rank here from its records with the default thresholds, and give the whole values the judge gives for the same records. A threshold, a watchdog status file, a TrainCheck file or Flight Recorder dumps given to that view raise `ValueError` naming them rather than be left unapplied: judge one rank with them, by its file and `--rank N`. A rank whose file cannot be read just now is unknown until the next look, two processes writing as one rank and a file holding another run's records are refused by name, and the folder's other runs are named, never read with it. Every step's whole values of that run come from `tensorquill.evidence.whole_norms(folder)` and MCP `get_series` with `whole: true`, with the same ranks kept out.

Two processes that send to one server under the same rank number are never combined. Each takes an attempt of its own (the clock in milliseconds), so the store keeps both as attempts of that rank and judges it from the one claimed last; when their records carry the slices label (a sharded model under a process group), the label names each writer's process-group rank and the whole values refuse the rank's slices by name (`rank_not_global`). Two that took the same attempt (started in one millisecond), sent one node after the other with `python -m tensorquill send`, are refused by the server: it keeps the rows sent first and answers the second with a conflict its words name (`send` exits 1), and the rank the label names that sent nothing reads `no_records`. Two such processes sending live were seen once, on one host: the store kept one's rows and counted the other's as not newer (`rows_not_newer`); what the live sender was told was not read. Without the label and with an attempt each, the two read as one rank started twice and no reader names the collision: only the server sees two senders claim one rank at once, and it does not say so in this version. Give every process its own rank.

Tested with two CPU processes started as two nodes of one process each (Gloo, one host, one clock), both ways, and OLMo-core's trainer through one folder; never on two machines.

### Ranks on several hosts

`examples/multi_host_check.py` runs the ranks on several hosts, each a Docker container with its own host name, address, disk and network stack, and the server with its judge in a container of its own. Each row seeds one condition (a host's network cut, a host killed, the server restarted, a host's clock moved hours ahead or behind) and checks the report it should give.

```sh
python sdk/examples/multi_host_check.py --list              # the rows; needs no Docker
python sdk/examples/multi_host_check.py                     # build, then every row once
```

What it cannot show: NCCL collectives and every GPU kind; capture overhead; separate kernels and clocks (the containers share the VM's kernel, its network bridge and its one real clock). Streaming has not been run from a training job to a server on another machine.

## Experimental eager and compiled comparison

Before training, call `tq.compare_compiled("my_model:build", blocks=["first", "last"], backend="aot_eager")`.
In a fresh interpreter the trusted, importable function `build()` returns an uncompiled FP32 model and
a list of (input, target) tensor pairs on one CPU or CUDA device. Use None for a forward-only target.
It compares that reconstruction only. Return the same shape twice around a different one to check reuse.
List blocks in the order they finish. Each must run once and return one tensor. Avoid randomness, hidden
state and user hooks. The experiment restores registered buffers, including nonpersistent buffers.

A target requests mean squared error. With targets for every case, `lr=0.01` also compares gradients
and plain SGD updates and repeats the sequence from the first eager update. Only the instrumented
forward is compiled. Choose `inductor` to exercise that backend. AOT eager exercises graph capture and
execution without proving native code generation. The report distinguishes backend submissions from
actual calls. The first differing block exceeds `atol + rtol * abs(eager)` (defaults 1e-7 and 1e-5).
A difference is an observation about these executions. Missing evidence gives an unavailable reason.

## Probe pass

`tensorquill.init(model, probe={"input_ids": fixed_batch}, probe_every=1000)` runs one fixed batch through the model every 1,000 steps and adds a probe to that step's record:

- **`histograms`**: a 64-bin histogram of each repeated block's output.
- **`attention`**: for each `scaled_dot_product_attention` call, named after the block it ran in, per head: the largest finite pre-softmax logit (`max_logit`), the mean entropy in nats (`entropy`), and `entropy_share`. The probe can also observe a kernel directly or switch modules for one forward. To switch a module, use `init(..., attention_readers=[reader])`, a `tensorquill.probe.AttentionReader` whose `modules(model)` names the modules it switches and whose `switch(module, unread)` switches one and returns the function that puts it back; the probe calls that after its pass whether the pass returned or raised. `tensorquill.readers.olmo_core.OlmoCoreAttentionReader` is one for OLMo-core ("OLMo-core"). The default reader switches Hugging Face models set to FlashAttention 2 or 3 to SDPA. With a reader that switched a module, `attention_note` says so. A module a reader could not switch, or a call it could not compute as the model's own kernel would, is named with why under `attention_not_read`, by the probe block that holds it (the key its attention would have); a reader whose `modules` raised is named under `attention_reader_failed`; a restore that raised is under `attention_restore_failed` and said in a warning. The evidence lists them under `not_checked` (`attention_not_read`: `modules`, and `readers`), a module whose restore raised from that probe on, as it may still hold what the reader put there. As for layers not read, the three attention kinds stay checked, each naming the modules not read at one probe or more under `modules_not_judged` (`coverage` `partial`); what the other probes read of such a module is still judged, and an incident on it stands. The kinds read unavailable when no module's attention was read (`coverage` `none`) and, from that probe on, when a reader could not list its modules, since which modules went unread is then not known. A reader whose `note` raised is named under `attention_note_failed` and the base's note is said; nothing went unread, so the evidence does not list it. Another thread's forward during the probe is never recorded, and OLMo-core's reader gives it the module's own backend; for a reader of one's own the switch is on the module, so such a forward goes through whatever the reader put there. The readers' switch is made after the FSDP2 units are gathered and held, and adds no collective. Tested on the CPU only.
- **`head`**: four numbers of the language-model head's logits on the probe batch.
- **`error`** instead of the above when the probe raised. The step itself is always written.

`probe` can be a tensor, a mapping of keyword inputs, or a callable `fn(model)`. It runs after the step's statistics are recorded, without the compiler, in eval mode and without gradients, so it causes no recompiles. On a model FSDP2 alone shards across more than one rank, every rank runs the probe at the same steps, the `probe_every`-th step ends of each session, since a probe one rank skipped would leave its peers' collectives waiting. Before anything else of the pass every FSDP2 unit is gathered, in the model's module order, each on its own, and held gathered while the probe's code runs, so the probe adds no collective of its own whether it returns or raises, before, inside or after the forward; the units are sharded again after it. So during the pass every rank holds the whole model's parameters unsharded: plan that memory on each rank. It has not been measured on a GPU. A unit whose gather raises is named, the other units are still gathered, and the probe's code does not run on that rank: its record says why. That unit's own gather is a collective FSDP2 may have left part-way, which nothing here can hold, so the other ranks can be left waiting on it. Under a mixed-precision policy the probe's inputs are cast to the units' `param_dtype` and its output to `output_dtype`, as in FSDP2's own forward, for a tensor, a mapping and a callable probe; on a PyTorch whose FSDP2 state cannot be held that way the probe does not run and its record says why. A rank whose capture stopped (also by `session.stop(error)`, also during the probe), or whose session was closed while the other ranks train on, still counts its steps and runs the probe at each of them, records nothing of it, and trains on: its optimizer hooks stay to count the steps, and in a loop that ends its steps by hand `session.step()` and `session.record_step()` still count them, so go on calling them after a stop or a close. A loop that stops ending its steps on one rank only, or a rank that stops stepping, is outside what can be held: the other ranks' next probe waits for it. When every rank has closed its session and the job trains on with the same model, each closed session still counts its steps and gathers the whole model at every probe step, until a new session is made on that model (its making takes them off, also when it raises) or the model is collected: a closed session holds its model weakly, so it never keeps the model alive. At `init` the ranks compare their probe options (a probe given, `probe_every`, how steps end, `start_step`, the number of FSDP2 units) through the default process group's store, with no collective, waiting at most 60 s for every rank, as the last step of `init` that can fail, so a rank whose `init` raises gives no options: when they differ, or a rank's options do not come, or a rank cannot read the store or put its own in, the probe is off on every rank and said once with the reason. A store call that fails is tried again until the wait runs out. For a resumed probe each rank also confirms matching options within the same deadline. A missing confirmation leaves the probe off. For a fresh start, a rank that loses store access after giving its options runs the probe on its own options and says so. A permanent partition after a rank has made its final commitment can leave peers with different decisions. The store alone cannot resolve that failure. While the probe runs the heartbeat says `probe`, which the server reads as a pause. There the probe does not wait for optimizers that step after the lead, and the activation compare (`replica_probe`) is not made: each probe record says why. Tested on the CPU with Gloo only, not yet on GPUs. A model sharded any other way across ranks (FSDP1, or sharded DTensors not made by FSDP2) keeps the probe off, said once. On a model FSDP2 shards over a device mesh of one rank (`fully_shard` on a mesh of one, or a hybrid mesh of one by one) there is no peer to wait, and the probe runs, as on the same model unsharded; afterwards every FSDP2 unit is sharded again, except after a probe that raised: the root unit then keeps its gathered parameters until FSDP2 shards it again at the next backward or a `state_dict()`, as FSDP2 leaves any forward that raised, and TensorQuill says nothing of them meanwhile. A unit that could not be sharded again is named under the probe record's `reshard_failed`, beside the probe's results or its error. What decides, at `init`, with no collective and no import: the model is sharded by FSDP2 alone, since any FSDP1 part keeps the probe off; the model's own mesh reads one rank; and, where a default process group is initialised, its world size is one. So a model on a one-rank slice of a larger mesh, in a job of several ranks, runs the probe as every rank of a model sharded across ranks does, the mesh decides when the environment or the group says one rank and the mesh lists more, and a mesh of one still runs the probe after its process group was destroyed. The environment is never read, and a model sharded after `init` is not seen. FSDP1 keeps the probe off on one rank too. The probe also runs on a model whose blocks are compiled one by one (`Module.compile` on each block) and adds no compiled entry there. Both are tested on the CPU only, not yet on a GPU; FSDP2 on the CPU needs PyTorch 2.7 or later.

To observe the FlashAttention function a model actually calls during a probe, resolve it through its module, for example `import flash_attn` followed by `flash_attn.flash_attn_func(q, k, v)` inside the forward.

```python
from tensorquill.readers.flash_attn import FlashAttentionReader

session = tensorquill.init(model, probe=batch, attention_readers=[FlashAttentionReader()])
```

Import the package before the probe. The reader temporarily wraps loaded functions and recognized Transformers cache entries. A function bound to a local name before the probe can escape observation. If the reader sees no call, the record says so. A model configuration alone cannot establish what ran. The observer returns the original result unchanged. It computes scores from the inputs for this probe only, which adds work and temporary memory.

Supported calls include dense, KV-packed and QKV-packed FlashAttention 2 and dense and five-dimensional QKV-packed Hopper calls with ordinary scaling and grouped heads. A variable-length call needs document boundaries. The reader refuses it by name, along with caches, unequal causal lengths, windows, dropout, soft caps, extra score terms and unrecognized signatures. See `attention_not_read`. Tested on CPU only with stand-ins.

`attention_readers=None` selects `tensorquill.readers.huggingface.HuggingFaceAttentionReader()`. A list or tuple replaces the selection. Include that instance explicitly to keep the switch. Empty leaves native SDPA observation. Order matters. A switch can redirect the call to SDPA, and an observer placed first with a loaded binding takes precedence over later switches. No second forward is attempted. Choose the OLMo-core reader explicitly for its backend substitution. Reader names must be unique. A custom reader can declare a printable `name` and otherwise uses its class name. Keep instances independently copyable and define their classes at module scope for spawning. The run manifest records the probe’s reader selection in `readers.attention`. A default reader that matched at startup appears in `capture.reader_matches.attention`.

Three kinds are read from the probe's records: `attention_collapse` (a block's mean attention-entropy share at most half its own baseline), `attention_uniform` (the share risen to 0.98 or more, at least 0.2 above its baseline) and `attention_logit_growth` (the largest pre-softmax logit at least twice its baseline). A change must hold on two probes in a row.

## Data progress and checkpoints

Both are opt-in.

- **Data.** Iterate `session.watch_loader(loader)` instead of `loader` to record which samples each step drew (a 64-bit BLAKE2b of their indices, never the samples) and the sampler's epoch. `batch_stats=True` adds token and loss-mask counts.
- **Dataset identity.** With `batch_stats=True` or `batch_refs=True`, the watched loader looks up dataset metadata at setup. You can supply `dataset_revision` and `dataset_name` directly. The same choices apply to Trainer. To read the same metadata yourself, use `tensorquill.data.dataset_info(dataset, session=session)`. The result is a dictionary of known fields or `None`. If a streaming source gains a revision later, call the helper then and pass its result as `session.data(indices, dataset=info)`. The step that uses it carries the observation. Earlier steps and the setup manifest stay unchanged.
  - The dataset's `origin` is `declared` for a value you supply and `observed` for one the loader or reader finds. It applies to the revision first, then the first known field in name, config, split order if the revision is missing. Fields from a different source carry their own origin. For example, a declared name beside an observed revision adds `"name_origin": "declared"`. A missing revision stays absent.
  - Put only public labels in metadata. TensorQuill strips recognized URL credentials and marks private paths as `<redacted:private_path>` before recording dataset fields and references. These checks are heuristic. Never supply private examples or secrets as labels.
- **Dataset readers.** By default, `tensorquill.readers.huggingface.HuggingFaceDatasetReader` (named `huggingface`) looks for a revision in `dataset_revision`, `_fingerprint`, `revision`, `fingerprint`, `info.version`, then `version`. For the name it tries `info.dataset_name`, `info.builder_name`, `dataset_name`, then `name`. It also reads `info.config_name` and `split`. Explicit values win, then outer datasets before inner ones.
  - Pass a list or tuple of reader classes as `dataset_readers` to `init`, `Session` or the standalone helper to replace the default. On the helper choose either `session` or `dataset_readers`. Use `[]` to keep only explicit and plain dataset fields. The run manifest lists the configured readers under `readers.dataset`, including defaults. Discovering a dataset later leaves the initial manifest alone.
  - Give each class a unique printable, nonblank `name` and a static or class method `read(dataset, *, fields)`. TensorQuill asks each reader in order for the still missing fields from `revision`, `name`, `config` and `split`. Return `None` for a miss or a nonempty dictionary of requested fields with nonblank string values. Each value takes at most 128 bytes in compact UTF-8 JSON, including quotes. The whole dataset entry takes at most 512 bytes. Long values are trimmed after sanitization. A refusal string, exception or invalid reply stops discovery and warns once per reader per session. Known fields stay available. Use importable classes for spawned workers and read only host metadata without waiting or changing the dataset.
- **Checkpoints.** Call `session.checkpoint(state)` with the dict you pass to `torch.save`, and `session.checkpoint(state, event="load")` with the one you resume from, before the first step. `session.checkpoint_files(folder, event=...)` does the same for a checkpoint folder. A save uses the step at the start of the call, even when a worker finishes reading the checkpoint later. Before the first step, `after_step` is null. Early saves handed over from workers retain their order alongside training-thread saves. An earlier save can share the record of its load under `more_saves` so the rollback can be checked. A save made while a recorded load still waits for its step (a loop that loads a checkpoint and at once saves the restored state) carries `after_load: true`, and the readers do not take it as one that load could have repeated; for any later load it is a save like any other. A training-thread save made before any step or just after `flush()` waits for the next step. A second save on the training thread with no step since the first takes its place, whether the first still waits or is on a step's record, with one warning where the two record different facts (their plain values compared; a tensor or other object is the same only where both hold that very object); two are kept, with no warning, where the first is a worker's save waiting from before the first step, or where only the second was made while a load waited. If the session closes first, a warning says why the save was left out. A checkpoint read before the session existed (a framework that restores before capture starts) is recorded from a note taken when it was read: `note = tensorquill.load_manifest(state, model, model_state=state["model"])` (or `tensorquill.checkpoint_manifest(state)` for a save), then `session.checkpoint_manifest(note, event="load")` once the session exists; the note given is not written to, only its top level is copied, so leave it as it is once recorded, and the load goes on the first step after the call. `checkpoint_files(folder, after_step=n)` places a save on the record of step `n` (for a load, `after_step=n` says the loaded checkpoint was saved after step `n`, written as `saved_after_step`) (a save another thread makes is handed to the training thread, which records it at its next step end, `flush()` or `close()`; one that finds no record in memory free of a save waits for the next step's, and at `flush()` or `close()` goes on the newest under `more_saves`), and a folder whose contents are not read (named by a URL, missing, unreadable, or of a layout TensorQuill does not read) is recorded with `contents` saying why; a resume from such a folder is listed under `not_checked`, never judged incomplete. `record_folder=True` also writes the folder's text on the record, a URL's without its userinfo, parameters, query and fragment, which can hold a key, a password or a signed token (`folder_removed` names what was taken out). Local paths can expose names. Opting in applies only to the checkpoint event. Config and dataset redaction still apply. For a prepared note pass `folder=` explicitly to include the location. A folder copied into the note itself is ignored. Where a URL's last `@` is past its authority and before its query and fragment (a secret holding `/`, or a path holding `@`), everything up to that `@` is taken out and named `userinfo_or_path`; where it is in the query or the fragment (a secret holding `?` or `#`, or a signed query holding `@`), the scheme alone is kept (`unsplit`). Any text holding `://` once its tabs and line breaks are left out is read as a URL, from its first character that is no space or control character; a scheme no URL parser takes (in quotes, or after a byte-order mark) leaves it no authority, so an `@` past the `://` takes out everything before it (`userinfo_or_path`).
- **Checkpoint readers.** Pass `checkpoint_readers` to `init`, `Session` and both standalone note helpers. The default classes under `tensorquill.readers` are `huggingface.HuggingFaceCheckpointReader`, `accelerate.AccelerateCheckpointReader`, `lightning.LightningCheckpointReader`, `peft.PeftCheckpointReader` and `torchdata.TorchDataCheckpointReader`. Pass a list or tuple of classes to replace them or `[]` to disable them. Ordinary PyTorch state and safetensors headers remain readable. The run manifest records the available readers under `readers.checkpoint` and any matching default at startup under `capture.reader_matches.checkpoint`.
  - A class declares a unique printable `name` and one or more static or class methods. Return `None` for no match or a reason string for unavailable evidence. A refusal or exception is recorded by name. The first claim or refusal for a file, key or name mapping wins. The two shipped folder readers give a specific component priority over a general model suffix.
  - `file_component(filename)` returns `model`, `optimizer`, `scheduler`, `scaler`, `rng` or `data`. `data_key(key)` returns True for state keys that track data position. `data_state(value)` receives a mapping and returns True if it holds a data position. The TorchData reader (`torchdata`) recognizes `_num_yielded` and `_sampler_iter_yielded` by presence. Omitting it from an explicit selection disables that recognition, which can affect a missing-data finding on resume. `saved_names(model, names)` maps a subset of live names to unique saved names if the ordinary comparison fails.
  - `layout(manifest, *, read_json)` returns a dict of known facts. Use `data_optional` or `rng_optional` (bool) for state a layout may omit, and `steps_completed` (a nonnegative signed 64-bit integer) for a proven update count. Only a listed local load supplies `read_json`, which reads listed regular JSON files up to 1 MiB each. Otherwise it is None. Independent facts combine and conflicting facts are refused. The judge reads the recorded `layout` without your code. Only notes without that field use historical recognition.
- **Resume configuration.** Pass `resume_config=tensorquill.training_config(optimizer, scheduler, model, ...)` at the save and at the load, and a resume that runs with other settings than the checkpoint was saved with is reported.

What is reported:

- `data_stalled`: steps advance without new data.
- `epoch_order_repeated`: an epoch in the previous epoch's order (`set_epoch` not called).
- `duplicate_batches`: two ranks drew the same batch.
- `loss_mask_empty`: judged from the token and loss-mask counts (`batch_stats=True`).
- `reply_terminator_masked`: judged from the reply-ending counts (`reply_endings=`).
- `resume_data_mismatch`: a resume repeated or skipped data.
- `resume_incomplete`: a resume did not restore a component (optimizer state, scheduler, scaler, RNG), or a trainable tensor is not in the checkpoint.
- `resume_config_mismatch`: the saved and the current configuration differ.

`python examples/data_checkpoint_check.py` shows all of it on CPU. Limits: names are compared, not values, so a checkpoint from a wrong source with the right shapes is a complete load; a save made just after a flush is recorded with the next step and is lost if the process ends first; wrapping the loader before handing it to Lightning or the `Trainer` is untested.

## What TensorQuill looks for on your objects

Use this table to see which measurements your model, batches and other inputs can supply.
You can record a run even when some of these measurements are unavailable.

| Object and input | Expected value | Where it is used | If absent or unusable |
|---|---|---|---|
| `session.record_training_loss` backward contributions | A normalized scalar per successful backward. The default name is `train/loss`. | Names independent evidence for one training update. | Pass None to cancel. Invalid contributions leave the group unidentified. |
| `session.record_step` loss and `loss_name` | A scalar loss. The default key is `train/loss`. | Names the logged series. You can supply another name. | Omit the loss to leave that series out. An invalid loss is rejected before recording. |
| Registered model, gate and optional owner | `Entry.family` identifies the entry. `Entry.source` defaults to `config`, can name another attribute or be None for the model. Supply positive integer expert counts and top-k, with top-k at most the count. The gate's own 2-D weight needs one row per expert. A flattened or managed FSDP1 gate can instead supply positive `out_features` or `num_experts`. A present `top_k` on the gate or designated owner must agree. | `scan` and automatic router capture check the selected entry and label any refusal. | Missing or raising source, bad path, wrong rows or conflicting top-k refuse affected routers. A missing optional held top-k adds no check. A child linear alone does not supply the gate's weight. |
| Watched block output | Floating tensor, or the first such tensor directly in a tuple, list or dict's values. | Layer statistics and probe histograms. | No recursive search. An unreadable result loses those measurements and is reported by the corresponding capture or probe path. |
| Repeated blocks on a model | Outermost eligible `ModuleList` or `ModuleDict` with at least two entries. For one class the first child must itself have children. For mixed classes they all must. If a `ModuleDict` directly contains a `ModuleList` or `ModuleDict`, TensorQuill looks inside instead. | Select blocks in registration order, once per module. | Without eligible blocks, automatic activation selection tries leaves, including a parameterized root leaf where requested. Invalid explicitly named layers fail setup. |
| Optimizer or update reader | A class-defined `tensorquill_updates()`, a callable reader taking the optimizer, or `after(optimizer, before)`. With `reads_before_step=True` also supply `before(optimizer)`. Return parameter/value pairs with detached scalar tensors, None or refusal text as supported. Optional `skipped(optimizer)` returns a scalar tensor flag or None. | Update sizes and optional skipped-step evidence. An explicit instance or matching type takes precedence over the optimizer method and built-ins. | No provider leaves the built-in Adam path where applicable. Invalid registration fails setup. A failing read is reported in update evidence. No usable flag means no skip inferred from it. |
| Router returning a map | At top level a boolean tensor with expert count as final width, one row per token when known, and a float tensor. The first matching float shape pairs with the map. | In the manual output path, count true routes after integer IDs have been ruled out. Paired zeros count as left out. | Without a same-shape pair, count true entries without a left-out check. A boolean map alone is insufficient. |
| Router input and output | Token count comes from all dimensions except the last of a first positional tensor of rank at least two and positive width. Return integer IDs, normally top-k per token, or select an index slot or extractor. The manual default takes the first top-level integer tensor before maps or scores. A score gate supplies floating logits with expert width. | Expert counts, shape checks and unassigned IDs. Negative signed IDs are unassigned. | Unknown token count limits shape checks. Bad IDs or a missing configured slot refuse counts. No guessed choices from logits for an indices layout. A missing logits extractor can leave counts available but entropy unread. |
| Router scoring | `softmax` by default or `sigmoid` on the router or entry. | Token entropy and maximum logit. Softmax also reports z-loss. | No z-loss for sigmoid. Unsupported scoring fails validation. Missing usable logits leaves entropy unavailable. |
| Checkpoint mapping | Counters under `step`, `global_step`, `epoch`, `iteration`, `steps` or `global_steps`. In the last key segment, `rng` or `random` indicates RNG. `dataloader`, `data_loader`, `sampler`, `data_state`, `data_position` or `dataset` indicates data where it begins the segment or follows a character that is not a letter or digit, and only a plural, a number or the words `state`, `states`, `dict`, `position` or a counter name follow it (`batch_sampler`, `sampler_state_dict`, `sampler_epoch`, `dataloader_1`), unless the entry is a module's state dict. A mapping containing `samples_seen` also counts as data. Nested iterator counters do not name separate components. | Checkpoint component inventory and matching to saves. The RNG test uses substrings. The data test does not match a word inside a longer one (`upsampler`, `perceiver_resampler`, `metadata_state`, or `batchsampler` written without a break) or a word followed by any other word (`dataset_proj`, `dataset_name`, `dataloader_kwargs`), whether the entry holds a tensor, a number or a mapping, and module weights saved under `sampler` are the model. Name a data position kept under such a key with a reader's `data_key`. | An unusable counter gives no position by itself. Without component evidence the resume may report a missing component. Trust for an unmatched load requires a reader statement or recognized historical layout. |
| Dataset and wrappers | Plain revision fields `dataset_revision`, `revision`, `fingerprint`, `version` take a string or integer other than bool. Plain `name` takes a string. Follow `dataset`, otherwise `data_source`, up to eight objects without revisiting one. Explicit revision and name win. | Attribute batches, references and loss-mask incidents. The shipped dataset reader also reads Datasets metadata in the order described with that reader. | Blank or unsupported plain values supply no field. TensorQuill skips callable metadata, sample containers and objects with nested fields. Use plain text for custom metadata. Missing identity is omitted. A failed metadata lookup stops discovery and warns. Batch counts and labels do not require provenance. |
| Batch `attention_mask` and optional pad ID | A compatible 2-D tensor. False or integer zero denotes padding in boolean or nonnegative integer masks. Floating binary masks need a one. Every value in an additive mask must be zero or at most −1000, with at least one value at most −1000. | Count padding and non-padding tokens. | Missing, ambiguous or incompatible masks fall back to matching the pad ID in inputs when available. Otherwise padding is unknown. |
| Token batch mapping | Tensors under `input_ids` or `tokens`. For targets use `loss_mask` first (positive floats or nonzero integers), then pre-shifted `shift_labels`, then `labels`. Ordinary labels skip the first position by default. `shift_labels=False` counts all positions. Default ignore index is −100. | Input and loss-token counts, recorded label convention and empty-loss-mask check. The separate [packed checks](#packed-targets) read aligned targets, position IDs and independent spans. | Non-tensor entries are ignored by these counts. Target tensors alone can supply size. Without usable targets no effective loss count is known. No usable inputs or targets means no token statistics. |
| Checkpoint tensor dictionary | Tensors and module extra state, with at least one tensor. Use a model name such as `model`, `net`, `module`, `network`, `weights` or `state_dict`, or parameter paths, weight/bias names or recognized buffers such as `inv_freq`. | Recognize a model and prefer conventional non-averaged names in a load comparison. | A cache name excludes model classification. EMA, SWA and shadow copies are not preferred as the primary model. An unrecognizable entry can leave the model unidentified. |
| Model or wrapped model output head | `get_output_embeddings()` returns one registered `nn.Linear` using the standard forward and floating weight, called with a floating first positional input. Alternatively set `probe_head` to its module name. | The probe reads the head's input and weight for logit statistics. | No head, different heads, a getter call that raises, an external module or an unusable call leaves the measurement unavailable. A bad explicit name or type fails setup. False turns this off. |
| Probe input | Callable taking the model, a tensor passed positionally or a mapping passed as keyword arguments. | Run the probe on the supplied input. | None disables the probe. Unsupported inputs fail setup. A failed probe supplies no successful probe measurements. |
| Tokenizer and chat template | `apply_chat_template` accepts a list of user, assistant, user messages with `role` and `content`, plus `tokenize=True`, `return_dict=True`, `return_assistant_tokens_mask=True` and an optional template override. Return aligned `input_ids` and binary `assistant_masks`, flat or batched with the first row used. | `scan` checks where the first assistant span ends against the declared terminators. It is a template observation. | Without a tokenizer scan adds no such finding. Without a reply specification, renderer, usable mask or identifiable terminator, or if rendering fails, scan reports not checked. It does not infer the batch's loss from this observation. |
| Reply-ending batch | One- or two-dimensional integer token IDs under `input_ids` or `tokens` and aligned targets. `shift_labels` overrides `labels`. A supplied `loss_mask` restricts eligible targets. A zero in `position_ids` starts a segment. A one- or two-dimensional non-floating `attention_mask` can identify real tokens. Supply the declared mask key, headers or sequence-end rule. | Count replies whose terminators are trained. | Without positions each row begins a sequence. Without usable attention, padding uses token rules and can be uncertain. Missing IDs, targets or a required reply mask, or incompatible shapes, leave the count unavailable with a reason. |
| Tokenizer helpers | `convert_ids_to_tokens(id)` returns a name and `decode([id])` returns text. | Name an observed token and skip decoded blanks at span boundaries. | Missing, raising or non-text results leave a numeric label or treat the token as nonblank, respectively. |
| Wrapped optimizer | An `optimizer` attribute whose value exposes `param_groups`. Follow up to three links. | `training_config` reads the underlying class, group options and rates. | A missing, self or unusable link stops the walk. Missing groups give no rates. A property that raises can propagate from this explicit snapshot helper. |
| Parameter names | Case-insensitive `embed` substring or `wte.weight` or `wpe.weight` suffix, then `norm`, `.ln` or initial `ln`, then `bias` or `.bias` suffix. | Group parameter changes in update trends. | Other names go in the matrix group. This does not suppress a measurement. |
| Logged scalar names | Whole words after lowercasing and splitting at non-alphanumerics. Timing, duration, speed, throughput, memory or utilization words, including `ms`, `sec` and `fps`, indicate wall-clock series. | Divergence comparison excludes these series. | Other names remain eligible for comparison. A substring within another word is insufficient. |
| Loader and sampler | Follow nested `batch_sampler` objects and their `sampler`. Optional `shuffle`, `rank` and `epoch` describe the source. Use ordered batch indices or supply `ids(batch)` on the host. | Attribute drawn samples, epoch and rank. | Missing attributes stay unknown. Out-of-order delivery disables automatic pairing. Without IDs there may be no batch hash, so repeated samples cannot be compared. |
| Custom attention reader and configured models | An instance with `modules(model)` yielding name/module pairs and `switch(module, unread)` returning a restore callable. It can supply a name and note. The shipped Hugging Face switch checks `model.config` and follows attribute names in a `sub_configs` mapping to find nested attention settings. | Probe attention and restore the chosen settings after one pass. | Without that configuration or mapping there is no corresponding switch or child traversal. Native SDPA may still be observed. Discovery or switch failures are reported in probe evidence. |

## Experimental update rounding

Use one sampler per contiguous BF16 or FP16 parameter, on a single thread and device stream.
Bind before training. The loop must independently know the signed FP32 change at each position.
For a controlled FP32 addition followed by a nearest-even cast, the calls surround the actual update.

```python
u = tq.UpdateRounding("block.weight", weight, master=None, samples=64)
u.before(delta, lr=lr, rounding="nearest_even", attempt=0)
with torch.no_grad():
    weight.copy_(weight.float() + delta)
u.after(weight, master=None, applied=True, attempt=0)
report = u.report()
```

Pass the actual FP32 master at construction and after the update if that master is updated first
and the low-precision copy refreshed. Pass a boolean tensor as `touched` to identify targeted rows.
Use `applied=False` for a skip, and None for an unknown delta, rounding mode or application.
A parameter's update RMS cannot supply a delta. A general optimizer step can have a different
casting order. Use this experiment only with independently established arithmetic.

Call outside compiled code. Start a fresh sampler and change the attempt number on restore.
An early CUDA report can say pending. Read it later, before the next observation replaces it.
Each rate describes its stated sample. To see the counts on the Runs page, save the returned
dictionary as JSON and open it under **Experimental update rounding**. Keep the file private.
It contains sampled weight values and stays in the browser when opened.

## Frozen parameters

A parameter that should stay frozen (a pretrained backbone under a LoRA adapter, an embedding table kept fixed) can still change.

```python
session = tensorquill.init(model, frozen_check=True)              # every parameter with requires_grad=False at init
session = tensorquill.init(model, frozen_check=["model.layers.*"]) # only names that match (fnmatch); one string works too
```

At each weight check the check reads `frozen_samples` (64 by default) fixed positions of each watched tensor and its norm, and raises `frozen_weights_changed` (an invariant) when they changed. A change is proven only at the sampled positions; elsewhere it is seen only when it moves the norm. It never keeps a copy of a tensor. `tensorquill.scan(model, optimizers, frozen_check=True)` lists what would be watched before a run.

## Check parameter expectations

Call `scan` once wrapping and optimizer setup are complete. After a successful restore, finish any
re-tying and optimizer reconstruction, then repeat the call on the live model before training resumes.
Run it outside compiled execution while the model is stable. It installs no hooks and retains no parameters.

```python
intent = {"trainable": ["head.weight", "head.bias"], "frozen": ["router.weight"]}
findings = tensorquill.scan(model, optimizer, parameter_intent=intent)
```

Each field is optional. Use exact registered paths, including wrapper prefixes such as `module.`.
The outer `torch.compile` wrapper is already removed for inspection. The lists or tuples in
`trainable` and `frozen` check `requires_grad` only. Check `optimizer_ownership` separately.
For PEFT, `lora_targets` maps a linear projection path to an adapter name such as `"default"`.
Both factors must be active, unmerged and trainable. `embedding_rows` maps an embedding module
path to a list or tuple of distinct nonnegative token IDs. Only the single active TrainableTokens
adapter can establish row ownership. A whole embedding's gradient flag alone cannot prove it.

Read `parameter_intent`, `lora_target` and `embedding_row` observations by name. A proven mismatch
is `found`. Unavailable evidence such as a hidden registration or a shard is `not_checked` with a reason.
Omit the declaration to skip these checks.

Use `weight_ties=[("embed.weight", "head.weight", "object")]` to require two names to refer
to the same Parameter. Each list or tuple entry supplies two distinct registered paths and a
relationship. Choose `storage` to require only shared PyTorch storage, which permits even
disjoint slices. Choose `same_view` to require shared storage with identical device, dtype,
offset, shape, strides and view flags. An equal-valued independent clone fails all three.

Each `weight_tie` observation names both paths. Missing aliases, computed weights and
hidden shard relationships are `not_checked`. Empty and meta Parameters can still be
compared by object identity alone. A checkpoint manifest cannot prove that the live
parameters are tied. Call `scan` explicitly after the loader has succeeded and finished tying.

## GPU memory, NVML and data wait

`tensorquill.init(model, system=True)` records, at each flush, the CUDA allocator's counters and, with the `nvml` extra, NVML's readings. `data_wait=True` records `data_wait` and `step_time` per step: the host time spent fetching batches. `session.watch_loaders()` turns it on later, and answers True when that call started it; `session.unwatch_loaders()` turns it off again, unless the session timed its data through `time_data` before that `watch_loaders()`, whose timing stays on. A fetch interrupted by stopping and restarting timing is left out of `data_wait`. A cached DataLoader `__next__` still works after you stop watching, and its fetches count once when a session watches again. An evaluation under `session.phase("eval")` is left out of both timings.

- `memory_growth`: allocated memory rose at six readings in a row, by at least 5% and 64 MiB.
- `memory_pressure`: reserved memory at 95% or more of the device total.
- `allocator_retries`: allocator retries or caught OOMs.
- `hardware_errors`: uncorrectable ECC or Xid events, as evidence about the node.
- `gpu_throttled`: thermal or power-brake throttling.
- `input_starvation`: over 20 steps, the median share of step time spent waiting for data is 0.3 or more, or has risen 0.2 above the first window's.
- `memory_imbalance`, in `--rank all` only: one rank's peak allocated memory is 1.25× the median and 1 GiB above it.

Limits: only the session's device is read; throttling between flushes is missed; only PyTorch's `DataLoader` iterator and `time_data` are timed.

## Projects, run names and comparing runs

```python
session = tensorquill.init(model, project="granite", name="baseline", config={"lr": 1e-5})
```

The run ID is still the identity: every file and every folder in a server's store is named by it. On a disk that folds case (macOS by default) a server refuses a run whose ID differs from a stored run's only in the case of a letter. The name is a label and may repeat. `project` comes from the argument, then `TENSORQUILL_PROJECT`, then W&B's project or `MLFLOW_EXPERIMENT_NAME`, then `uncategorized`. Rank 0 writes the run manifest, `<run_id>.run.json`, beside its `.jsonl` file at `init`. A run ID holds at most 171 bytes of UTF-8.

On the primary writer of rank zero, inspect `session.manifest` for the Python, SDK and PyTorch versions and the options in `capture`. For example, `capture.grads` and `capture.weights` give the number of steps between readings, with zero meaning off. `capture.layers` holds the selection mode or a bounded list of selected names. A layer filter is run only during selection. Whether the training loop weighted a loss is known only when it records the contributions on a step.

If a sharded probe requires all ranks to agree, rank zero records its local request as `capture.probe_requested = true`. At that point `capture.probe` is `null` and `capture.probe_status` is `"awaiting_rank_agreement"`. Check step records for probe results or `probe.not_run` for a rejected request.

`readers` lists the choices available at initialization for gradients, automatic routers, datasets, checkpoints, probe attention and optimizer updates. `[]` means the family has no such readers. `capture.reader_overrides` names the families supplied explicitly, including empty selections. `capture.reader_matches` reports the automatic matches known then. A later encounter with a dataset or optimizer leaves setup unchanged. With `updates=True`, `readers.update` lists registrations by optimizer instance and then type, using a static name, function name or class name. An empty registration table still allows native update measurements and optimizer-provided readers.

On a local restart with the same run ID, the earliest valid `created_at` stays and the newest setup replaces the old one. `numerical_settings.starts` counts consecutive starts with the same settings. See `numerical_settings.earlier_starts` for previous settings and `earlier_attempts` for changes in hardware, versions, world size or the resolved transfer switch. Each list keeps at most eight entries, preserving the first and most recent entries when space runs short. A corresponding `_left_out` count reports omissions. Other ranks and concurrent secondary writers keep separate local `.settings.json` files. A fresh directory has no local history to merge.

Each run folder also numbers its own starts. At the first start it records, the folder draws a random 32-character token, `numerical_settings.origin`, which is made from no host name, path, time or run ID, and sets `numerical_settings.origin_start` to 1. Every later start the folder records adds one, so the number is never below the starts the block shows. The token is made only when the folder holds no numerical settings of this run: no manifest, one that cannot be read, another run's, or one without the block. A folder whose settings of this run have no well-formed pair, because a version without the two keys wrote them or the pair was damaged, never gets one: its manifests go out without the two keys, what is left of a damaged pair is taken out, and the server counts them by the time their settings were read, as described below. The two keys are never shortened or dropped to fit a size limit, do not count toward the 16,384 bytes of the block, and are not copied into `earlier_starts`. Settings that are over that limit by themselves are replaced by a reason (`not_read`); the earlier groups go with them and stay counted in `earlier_starts_left_out`, and later starts go on counting. Other ranks' `.settings.json` files do not carry them. A start that wrote no manifest to a folder, because the write failed or the run keeps no local records file, sends a manifest without them. A copy of a run folder carries the same token, so continue a run from one copy only.

When rank zero streams to the same store from another directory, the server merges the setup with `runs/<run_id>/run.json`. For each folder token it keeps the highest `origin_start` it has counted, for at most 16 folders per run. A manifest at or below that number is a repeat or an older start's document: it changes nothing in the stored `run.json`, whatever history and other facts it carries and whichever sender or file brings it, also after a server restart. A higher number adds exactly the difference, the newest starts of that folder's history, in order. While the stored settings are still one folder's own block, with nothing else merged into them, that folder's later manifest replaces them with its own history and its own count of groups left out, unless its settings block was replaced as too large. Otherwise, when some of those new starts are in groups the folder itself left out, the server adds to `earlier_starts_left_out`, which counts groups, not starts: all of the folder's left-out groups when every start in them is new, otherwise one. New starts that the manifest neither shows nor counts as left out, as after settings over the limit, add one group to that count. The group that follows them stays a group of its own. The server records the folders it has counted in `origin_starts` of the stored manifest, or in the two keys themselves while the stored settings are one folder's own.

A manifest whose token and number are well formed, but whose number is below the starts its block shows plus one for each group it left out, cannot say which of those starts are new. It changes nothing in the stored `run.json`. Only as the first settings a store receives for a run is it stored, without the pair, and its folder is then counted as far as the block shows, so a later number of that token adds only what lies above that. No manifest written by this SDK has such a number.

A manifest whose settings carry no well-formed token and number, and one of a seventeenth folder, are counted by the time their settings were read (`numerical_settings.read_at_utc`). The server keeps the newest such reading it has counted in `unidentified_read_at_utc` of the stored manifest. Only the server writes that key, and one that arrives in a manifest is dropped. Settings read later than that add one start, the one that wrote the manifest: it joins the store's current group when its settings are the same and opens a new group otherwise. While the store holds settings of the run, settings read at that time or earlier, or without a reading of at most 40 bytes that reads as a time, change nothing in the stored `run.json`, whichever sender or file brings them, also after a server restart. A manifest without numerical settings changes neither the stored settings nor anything counted. The earlier starts such a manifest lists are not read; only the first settings a store receives for a run are kept with the earlier starts they list. A run started with `init` keeps a local records file by default, and its folder has a token, so counting by reading time is the path of a run that keeps no records file, of a start whose manifest could not be written and of a manifest written by hand.

The count of starts is exact when every folder of the run has had its own token since its first recorded start and the run has at most 16 folders: each start is counted once, shown in its group or behind `earlier_starts_left_out`. In the other cases the store can show fewer starts than happened, and with the manifests this SDK writes it never shows more. Among the starts counted by reading time, not counted are the second of two whose settings were read in the same second, one whose manifest arrives after one with a later reading or comes from a machine whose clock is behind, one whose folder's settings are unchanged, because its manifest keeps the first reading of its group, and the earlier starts that only such a manifest's history shows. The starts of a manifest whose number is below what its block shows are not counted either. The settings shown as current can then be those of an earlier start. A copy of a run folder shares its token: a manifest of the copy at a number the store has already counted changes nothing, and above that number only the difference is counted.

The server allows 16,384 bytes for numerical settings and 6,144 bytes for earlier attempts. To fit the merged setup into 65,536 bytes, it can omit `config` (marked by `config_left_out`) and shorten the histories. If it cannot read or save the setup, it logs the problem and still accepts valid rows.

Use public identifiers such as `org/model` or relative labels in run metadata. Keep secrets, personal information and training examples out of the run ID, labels and configuration. TensorQuill uses the run ID in filenames and preserves it for matching records.

Before recording labels and nested configuration locally or on a stream, TensorQuill strips URL user information, parameters, queries and fragments. It masks recognized credentials and private paths, including home directories, Windows shares and file URLs. A private project label becomes `redacted`. Pass ordinary JSON values in config. TensorQuill records a tensor passed directly as a value as `<Tensor>` and keeps only the type name for sets and namespaces. Other objects may run their own text formatting. Invalid explicit project names are still refused. Config values such as `{"_tq_redacted": "redacted_private_path"}` contain no path hash. The manifest counts redactions by reason in `omissions_and_redactions.counts`. Reading an older manifest filters these fields without rewriting the original file.

These heuristics can miss custom paths, encoded secrets and ordinary-looking text. Check files before sharing them. To apply the same checks to a string, use `from tensorquill.manifest import sanitize_text, sanitize_url`. For example, `sanitize_url("https://example.org/shard?part=1")` returns `"https://example.org/shard"`.

Rank 0 records and streams the same setup, capped at 60,000 bytes of compact UTF-8 JSON. TensorQuill filters reader names, setting values and hardware descriptions before shortening them. The limits include quotes, escapes and separators. Each run name and group gets 256 bytes. Reader names over 64 bytes are omitted from both the available readers and startup matches. Each omission counts toward `setup_fields_omitted`. Up to 32 tags fit in a 1,024-byte array, with 64 bytes per tag. If the combined setup exceeds its budget, TensorQuill drops trailing tags first to keep the capture settings. `tags_omitted` includes those drops and skipped tags. For a one-shot iterable only the first skipped tag is known.

Keep important settings such as `lr` and `seed` at the top of `config`. The SDK takes scalars first and divides the remaining traversal allowance among nested collections. It inspects up to 2,048 nodes and keeps up to 256 items per collection, 32 levels and 20,480 bytes in total. Keys get 128 bytes each and strings 512. A large vocabulary can become `{"_tq_truncated": true, "type": "dict", "len": 100000}`. For a fully inspected, clean value, `sha256` can carry the first 16 hex digits of the SHA-256 digest of its compact UTF-8 JSON with sorted keys. A container that exceeds the traversal allowance gets no digest.

Check `session.manifest["omissions_and_redactions"]` when present. Its counts include omitted keys and shortened fields. Up to 32 sample paths use known numeric positions such as `config.3` for the fourth supplied entry, so a sensitive key cannot become a sample label. `additional_paths_omitted` counts unsampled omissions and redactions. A manifest with `config_left_out: true`, including one from an older sender, has an unknown configuration.

- **`runs <folder or store>`** lists one row a run, by project: name, run ID, run state, how many ranks, last step, incidents by class, the first incident and how many kinds were checked.
- **`compare A B [C ...]`** takes each run by ID or name at `--source` (default `tensorquill-out`), or as a path, and says what differs in the setup, what was checked in one run and not in another, the incidents with each run's first step, and, for two paired runs, where the two part.

## Compact evidence and the trigger

**Compact evidence.** For an MoE run the per-step `samples` are nearly the whole evidence file. `--compact` writes the file an agent reads, `<input>.evidence.compact.json`, with the samples around each incident only (`--compact-window`, 5 recorded steps by default).

**The trigger.** With `--watch`, `--on-incident COMMAND` starts a command and `--webhook URL` posts JSON, once for each new incident. Nothing is started or sent without one of the two.

```sh
python -m tensorquill run.jsonl --watch --compact --on-incident 'my-agent "Explain the $TENSORQUILL_INCIDENT_KIND incident in $TENSORQUILL_EVIDENCE"'
python -m tensorquill store/runs/r --rank all --watch --webhook https://example.com/hooks/tensorquill
```

- By default invariants fire, and a stall that has reached `critical`. `--fire-anomalies` adds the anomalies, and `--fire-kind KIND` adds one kind by name.
- The command is one string run by the shell. It gets the incident as JSON on standard input and `TENSORQUILL_EVIDENCE`, `TENSORQUILL_RUN_ID` and `TENSORQUILL_INCIDENT_ID` among its variables. It is started and not waited for.
- Failures are printed and never stop the watcher; a failed command or post is tried again on later looks, 4 tries in all.
- Only a watcher of a server's store can fire for a hang. Two watchers must not share one evidence path.

## For a coding agent: a read-only MCP server

`python -m tensorquill.mcp_server PATH` (installed, also `tensorquill-mcp PATH`; it needs the `mcp` extra) serves one run's evidence to a coding agent over MCP (stdio). `PATH` is a records file, an evidence file or a run folder in a store. It has six tools, and all six only read:

| Tool | Gives |
| --- | --- |
| `list_incidents` | The incidents with their kind, class, first step and what they name, a page at a time, plus the run state and what was not checked |
| `get_incident` | One incident in full |
| `get_series` | One layer's, parameter's, router's or logged scalar's values, or a step's token and loss-mask counts (kind `data`), over a step range |
| `get_all_ranks_status` | For a run folder: which ranks are judged, unknown, clean or showing incidents |
| `list_runs` | The runs kept beside this one, by project: name, run ID, run state, rank count, last step, incidents by class, first incident |
| `compare_runs` | Two or more of those runs by ID or name, every rank of each: what differs in the setup, in what was checked, and in the incidents |

It follows a live run: the path is read again at every call. No answer is longer than 50,000 bytes, errors included: the whole reply line is counted, with its newline. An answer too long for it is cut where it matters least and says where under `truncated`. Incidents leave last, from the end of the list, with `incidents_omitted` counting each one left out, and an incident that is listed keeps its `id`, `kind`, `class` and `step` whole. `list_incidents` gives a long list a page at a time: `pagination` says where the page stands (`offset`, `returned`, `total`, `remaining`), and while `has_more` is true, `pagination.next_call` is the call for the next page, so following it until it is null reads every incident once. A page holds as many incidents as fit, which can be fewer than `limit` (default 50, at most 200). A list that does not fit one answer and was asked for with no `order` is in `priority` order (invariants, then anomalies, then observations, then any other class, each by step, kind, rank and id), so the first page holds what matters most; `order`, `offset` and `incident_class` choose otherwise. If the run's list changes between two pages, the next page says `snapshot_changed_since_cursor: true` and gives the length it had as `previous_total`: the pages read so far may then miss or repeat an incident, and the list is started again for a complete one. Two reply lines can be longer, both made so by the client's own request: one that carries a request id about as long as the line itself, and the error for an unknown method with a name that long. A URL's credentials and query, a credential and a private path that a run recorded are not shown, in an answer or in an error: the rule for recorded labels is applied again as the server answers, also to files written before it, and `<redacted:private_path>` or `<redacted:credential>` stands in their place. The paths the server itself was started on, and those it reads or names itself in an answer (the run folder, the folder of runs, the records beside an evidence file), are shown as given; a path a run recorded is not, wherever it lies. While a tool call is answered, a Python audit hook refuses a write, a new process or a connection on the answering thread; the hook is added at the server's first tool call and stays in the server's process, never in a training job. A long series is thinned to 200 points with the stride reported; the first value that is not a finite number, the first integer too large for a float, the maximum and the minimum of each column `over_range` summarizes are kept first, then both ends, and `thinning` lists the extrema left out, with a call for each that reads the steps around it (with `whole`, every nth step is shown instead, and there is no `thinning`). A series is the run as it stands; with `attempt` (an attempt's number, as get_incident gives it in `incident.attempt` where the incident names its own, else in `incident.batch.attempt` where it has a `batch`, and for a resume incident in `incident.changes[].attempt`, one for each resume) `get_series` gives that attempt's own rows instead, those a later attempt rolled back included, a point for each row written or logged in that attempt, lists at most 16 of the rank's attempts in order under `attempts`, and refuses an attempt the rank does not have rather than read another. For a run folder it runs no detector: the incidents come from the server's own reports. On a cluster that refuses inbound HTTP the client can start the server on the head node through SSH, as [RUN_ON_YOUR_JOB.md](RUN_ON_YOUR_JOB.md) shows. The page to give the agent is [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md). No live agent has used it yet.

## Overhead

Router-only capture is the default for MoE models, and full capture is an opt-in debugging mode. On Granite under Inductor, router-only capture measured +1.53% of a step on an A100 (83 paired rounds, a 95% interval of +1.29% to +1.87%; Dec 3, 2026) and +0.54% on an RTX PRO 6000 (three paired rounds), where full capture with defaults cost +4.15%; [VERIFICATION.md](VERIFICATION.md) has the later measurements on other models. A small model makes the fixed per-step cost look large, so measure at sizes close to the real job: [`examples/overhead_harness.py`](examples/overhead_harness.py) measures TensorQuill's added step time against capture off, and `examples/gpu_check.py` fails on any graph break, recompile or CUDA-graph skip.

## OLMo-core

Add the callback to the trainer once it is built, not to its config (a callback in the config enters the config OLMo-core saves with the run):

```python
from tensorquill.integrations.olmo_core import TensorQuillCallback

trainer = config.trainer.build(train_module, data_loader)
trainer.add_callback("tensorquill", TensorQuillCallback(run_id="my-run"))  # keyword arguments go to tensorquill.init
trainer.fit()
```

OLMo-core is not an extra: install `ai2-olmo-core` as the training job does. `tensorquill.integrations.olmo_core` is the only module that imports it. Read and tested against OLMo-core 2.6.0 with PyTorch 2.11, on the CPU only; nothing of it has run on a GPU.

What it carries now, each through a call a plain PyTorch loop makes the same way:

- Capture starts in `pre_train`, after any checkpoint is loaded and before the first forward, at a priority above every OLMo-core callback's. A resumed attempt continues OLMo-core's numbering and records nothing for the restore.
- How many microbatches each update covered (`microbatches`), worked out in `pre_step` from the batch's shape and the train module's `rank_microbatch_size` as OLMo-core splits it, an uneven last microbatch included.
- The dry-run batch OLMo-core runs before training is left out of the first update's record: `pre_train` opens `session.not_a_step()` and the first `pre_epoch` ends it. The hooks still run in it, so on a compiled model they are traced in that first call.
- The metrics OLMo-core records for that dry-run batch (`train/masked labels (%)` in 2.6.0), on step 0 or on the step a resumed attempt loaded, are not forwarded, whatever the names, nor is a value recorded on that step under one of those names before or after the dry run; every other value of that step is, a save's or load's duration and an evaluation at start-up among them. Each name is read as OLMo-core's `Trainer.record_metric` takes it (first or `name=`, the namespace fourth or `namespace=`), whatever stands in that method's place; a value whose name is given otherwise cannot be told apart and is forwarded, said once.
- One record per optimizer update (`auto_step=False`), numbered with OLMo-core's `global_step` (from 1), with every parameter group's learning rate.
- Each parameter's gradient norm before clipping (read in `pre_optim_step`), and the total norm OLMo-core clipped with as `clip_grad_norm`, for any optimizer, checkpoint steps included. Without `max_grad_norm` there is no total.
- SkipStepAdamW's skip flag, or any optimizer's tensor `step_skipped`, on each update's record (`session.step(skipped=...)`): an update it skipped reads `step_skipped_by: "optimizer"`. A `step_skipped` tensor that is not 0-d is not given; the step is told why instead (`skip_flag_not_read`), so each update reads skipped with that reason and the evidence lists it as not checked, and capture goes on.
- With `TensorQuillCallback(updates=True)`, each update's size per parameter (`update_rms`), read by an optimizer step post-hook after the step and before OLMo-core clears the gradients; SkipStepAdamW through `SkipStepAdamWReader`, registered for it unless `update_readers` gives a reader of its own, so an update it skipped has no size. SkipStepLion is named as not read.
- On a model FSDP2 shards across ranks (tested on two CPU ranks over Gloo), each rank's own norms are its slices and the ranks' records combine into the whole values ("Several ranks"). The total OLMo-core clipped with is reduced across ranks, so each rank records the job's value, marked so (`record_grad_norm(..., whole=True)`, `clip_grad_norm_whole`). SkipStepAdamW decides from the loss reduced across ranks, and every rank records its skip on the same update.
- No host read of a tensor in the callback. The calls that can flush run inside OLMo-core's `cuda_sync_debug_mode(0)`, since OLMo-core turns CUDA's sync-debug warnings on after its first metrics.
- The trainer's metrics, each a scalar row on the step OLMo-core recorded it at (`session.log(values, step=n)`), never a step: what OLMo-core hands its callbacks' `log_metrics` every `metrics_collect_interval` updates, at a checkpoint save and at the end, the losses, evaluators' values and other callbacks' metrics alike, also from OLMo-core's bookkeeping thread. A metric OLMo-core reduced across ranks is marked the job's value (`whole=True`, `"whole": true` on the row): one it recorded with a reduce type, and those OLMo-core 2.6.0 reduces before it records them with none, its total norm (`optim/total grad norm`), the loss under a skip-step optimizer (`train/CE loss`), the perplexity worked out from it (`train/PPL`), the skip flag (`optim/step skipped`) and the values its own `EvaluatorCallback` records for each evaluator. Any other row is unmarked, which says nothing of where its value came from: a callback's own metric, the evaluation time, the learning rates. `TensorQuillCallback(metrics=["train/CE loss", "eval/"])` narrows them to exact names and prefixes ending with `/`, and `metrics=False` forwards none. OLMo-core's own tokens per second and MFU (`throughput/device/TPS`, `throughput/device/MFU` and their `(actual avg)`) are left out, so that the throughput and MFU on TensorQuill's records are computed from its own records, not taken from the trainer. A value `log` refuses is left out alone, said once by name.
- System readings are on (`system=True`) unless `system=False` is given, and the tracker mirror is off (`mirror_scalars=False`), so a value OLMo-core also gives W&B is recorded once, on OLMo-core's step. Every other keyword argument is `init`'s, passed on unchanged: one `init` does not take raises `TypeError`, and `auto_step=True` or `mirror_scalars=True` is refused.
- While one of OLMo-core's evaluators runs (its `EvaluatorCallback`: at start-up with `eval_on_startup`, every `eval_interval` updates, at the finish with `eval_on_finish`), the session is in the `eval` phase (`session.phase("eval")`, back to the phase it interrupted after it, also when the evaluator raises), and each evaluation batch ticks it (`session.tick()`). The beat file and the server's status say the rank is evaluating, the evaluation is not in the next update's `step_time` with `data_wait=True`, and a long one that keeps ticking is not read as stuck. An evaluation another callback runs is not marked: put `with trainer.callbacks["tensorquill"].session.phase("eval"):` around it and call `session.tick()` once a batch.
- Each checkpoint OLMo-core saves or loads is on the record (`session.checkpoint_files(folder, event=..., after_step=n)`): a save on the record of the step in its folder's name (`step<n>`), also an asynchronous one that completes later on another thread, while that step's record is in memory, else on a later one; a load on the first step after it, with the step in its folder's name as `saved_after_step`, also one OLMo-core made before capture started. The location stays private by default. Use `TensorQuillCallback(record_folder=True)` to record it. This can expose a user or bucket name. TensorQuill strips URL userinfo, parameters, query and fragment. The `folder_removed` list names removed parts (`userinfo_or_path` where a secret cannot be told from a path holding `@`, `unsplit` with the scheme alone kept where the `@` is in a query or a fragment). TensorQuill reads nothing in an OLMo-core folder: no component is claimed, `contents` says why (`layout`, `remote`, `missing`, `unreadable`), nothing in it is opened or fetched, and a resume from it is listed under `not_checked` (`resume_state`), not judged. A record's `save` is one save; a save still waiting for a record free of one when the newest is written (by `flush()` or `close()`) is on the newest too, under `more_saves`, with its own `after_step`, and the readers judge a resume from it as from any save. A save from either thread still waiting at `close()` with no step in memory (none since the last `flush()`, or none at all) is left out, said once.
- The probe's attention on blocks that call FlashAttention 2, 3 or 4 or Transformer Engine through OLMo-core, with `TensorQuillCallback(probe=..., attention_readers=[OlmoCoreAttentionReader()])` (`from tensorquill.readers.olmo_core import OlmoCoreAttentionReader`; not added by the callback, so without it the probe records as before). For the probe's pass each attention module whose `backend` is one of OLMo-core's FlashAttention 2, 3 or 4 or Transformer Engine backends, each of which OLMo-core 2.6.0 calls causal, has it replaced by a PyTorch backend calling `scaled_dot_product_attention` with the same heads, scale and window, grouped query heads repeated, and document lengths (`cu_doc_lens` with `max_doc_len`) as a mask keeping each query to its own document, and gets its very backend object back after the pass. A KV cache, `local_k_slice`, document lengths given apart for queries and keys, or documents that do not start at each row of the batch or do not cover it, are computed by the module's own backend and the module is named under `attention_not_read`; a backend of another class, a window other than `(left, 0)` or none (the only ones OLMo-core's attention builds), context parallelism on, or a dropout above 0 (which OLMo-core's FlashAttention 2 backend applies also in eval mode) is not switched and is named there too, and the attention kinds stay checked, naming it under `modules_not_judged`. Held on the CPU against a backend of the tests' own, of FlashAttention 2's class, that computes what the flash backends compute without calling `scaled_dot_product_attention` (OLMo-core builds only PyTorch's backend without CUDA): the switched module's output equals it within 1e-5, also with a softmax scale of the module's own, and training after a probe is bit for bit that of a run without one. Not yet run against FlashAttention on a GPU.
- A clean fit writes the end file; a fit that raises closes the session with the exception. An error of the callback's own stops capture with one warning (`session.stop(error)`) and never reaches training; the callback still ends each update on the stopped session, so on a model sharded across ranks that rank runs the probe at the same steps as the others. One callback per trainer records.

Run on a GPU on Dec 18, 2026 (one H200 and two L40S, PyTorch 2.11.0, OLMo-core 2.6.0; [VERIFICATION.md](VERIFICATION.md) has each row): the callback on a 275M-parameter model of BF16 parameters on a hybrid mesh of one by one, uncompiled and with blocks compiled one by one, and on two FSDP2 ranks with SkipStepAdamW's update sizes and skip decision. Not run on a GPU: the attention reader against a FlashAttention or Transformer Engine backend, a job on two nodes, and whether that model's training is bit for bit unchanged, which its own runs do not repeat.

Not read yet: what an OLMo-core checkpoint holds (the state at a save, the folder's files and `config.json`, the scheduler's expected rate, RNG fingerprints), and how long evaluations and saves take.

## Things to know

- **One records file per writer, locked on POSIX only.** `init` holds an advisory `flock` on `<run_id>.rank<N>.jsonl` while its session is open, and a second process writing the same run ID and rank at once writes `<run_id>.rank<N>.<pid>.jsonl` beside it, with a warning. Where Python has no `fcntl` (Windows) the file is written unlocked and nothing is said, so two such processes there append to one file.
- **Capture off.** `tensorquill.init(model, enabled=False)`, or `TENSORQUILL_DISABLED=1`, returns a `tensorquill.DisabledSession`. Its `current_phase` is always `"train"`, its `next_step` None, and its `closed` turns True at `close()` or the end of `with session:`. With `capture=` not given, `TENSORQUILL_CAPTURE=routers` or `full` chooses the mode. `init` warns once about a `TENSORQUILL_*` environment variable that no part of TensorQuill reads.
- **A records file in the gzip form.** `init(compress="gzip")`, or `TENSORQUILL_COMPRESS=gzip` when `compress=` is not given, writes `<run_id>.rank<N>.jsonl.gz` in place of `<run_id>.rank<N>.jsonl`. A rank's file keeps its form: a session that finds its rank's file already in the folder appends to it in the form it has.
- **What can wait or raise in training.** Once `init` has returned, TensorQuill's own monitoring issues no collective, waits for no other rank and raises nothing into the training loop. The two explicit calls `tensorquill.distributed.replica_spread(params, group)` and `session.record_replica_spread(group)` are collectives.
- **The writer queue is bounded** at about 400 steps. Training never waits for the writer: when the queue fills, capture stops with one warning. Nothing is deleted for you.
- **The free-space reserve.** Capture also stops this way when the filesystem that holds the records file has less free space than `init(min_free_bytes=...)`, 1 GiB by default, so that the records file does not take the room the job needs.
- **A restarted job can carry an earlier start's launch.** Restart keys under a torchrun launch with several agents (nodes) are not supported in v1: there a restarted rank can take the earlier start's run ID and launch.
- **Mixed precision.** Pass the run's scaler: `init(..., scaler=scaler)`. `torch.amp.GradScaler` skips `optimizer.step()` when gradients overflow, so the optimizer hooks alone would miss those steps.
- **Manual steps.** With `auto_step=False` (Megatron-LM, DeepSpeed ZeRO stage 1 or 2), call `session.step()` once at each optimizer-update boundary; `session.step(skipped=True)` records an update that was due and skipped. An optimizer that decides on the device whether to apply its update (OLMo-core's SkipStepAdamW) gives its flag as a 0-d tensor, `session.step(skipped=optimizer.step_skipped)`: 1 skipped, 0 applied, read at the flush and never on the training thread; a flag that is neither is never read as applied, and the evidence names those steps under `not_checked`, where `grad_spike` and `update_spike` read `unavailable`. A flag that cannot be given as a 0-d tensor (one a parameter group, say) is told instead, `session.step(skip_flag_not_read="why")`: the update reads the same way, with that sentence as `step_skipped_not_read`. A one-time warning says so when 10 optimizer steps run and none is on the model's parameters. `session.next_step` reads the number the next `session.step()` without `step=` takes: `start_step` at first, N + 1 after `step(step=N)`, the same number again after a step end cut short and taken back. A stopped session still counts its steps, and so does a closed one where the probe runs on every rank (see "Probe pass"); any other closed session counts no more. Read before and after a call, it tells whether that call ended a step, as the Accelerate integration does to put a loss on its own step. Reading it moves nothing.
- **A warm-up that is no step.** A forward and backward before training that is not a step (a warm-up or a dry-run batch, often the model's first compiled call, where the hooks must be traced) goes inside `with session.not_a_step():` (or `marker = session.not_a_step()` ... `marker.end()`). Nothing of it reaches a record: no layer statistic, router count or entropy, `data()` note, gradient or total norm read with `record_grads` or `record_grad_norm`, update size or spread. At its end the step in progress holds again what it held at its start, so a marker between two microbatches keeps the first, and a total recorded inside it leaves the step's own total and its `whole=True` mark as they were. The step count does not move. While it is open the heartbeat says phase `not_a_step`, so the server reads the rank as starting or paused, not stuck, and the data wait and step time leave it out. `log()` without `step=` and `checkpoint()` are kept. A step that ends while it is still open ends it first with one warning, and nothing that ran inside it is on that step's record, the gradients a backward inside it left included; what `record_step` is given (its norm, loss and scalars) is. `close()` ends it without a word. Clear the warm-up's gradients before the first step, as for any batch not trained on.
- **Your own code around TensorQuill.** Wrap the calls you make to TensorQuill as you see fit; when that code raises, `session.stop(error)` stops capture for the rest of the session with one warning naming the error, as a failing sink does: training goes on, and the file reads `capture_stopped`, not closed. In a loop that ends its steps by hand, go on calling `session.step()` (or `session.record_step()`) after the stop: on a model sharded across ranks the stopped rank still runs the probe at those steps with the others.
- **Clipping.** Gradient norms are read just before `optimizer.step()`, which is after clipping. The spike detector therefore uses the pre-clipping `clip_grad_norm` for the whole run whenever the run clips.
- **Gradient accumulation.** A hook runs on every forward pass; router counts add all of a step's microbatches. Give the count with `session.record_microbatches(n)` before an automatic update, pass `microbatches=` on a manual step, or note each microbatch with `data()` so the record says how many the update covered (`microbatches`). The accumulated gradient is the unit: the gradient is read once an update, after its last microbatch, and no statistic of one microbatch's gradient is recorded, which the evidence's `microbatches` block says where an update covered more than one (`per_microbatch_gradients`: `available` false and the reason). Between microbatches the gradient is not always there to read: on FSDP2 it holds the running sum, and on a mesh that delays its all-reduce to the last microbatch (OLMo-core's HSDP, also on one GPU) it holds nothing until then (seen on one H200 and on two L40S on Dec 18, 2026, PyTorch 2.11.0, OLMo-core 2.6.0).
- **Several optimizers on one model** count as one step per training iteration: the first optimizer that ever steps leads and its steps end TensorQuill steps. `tensorquill.init(..., ends_step=optimizer)` names another. `session.is_follower(optimizer)`, asked just before an optimizer steps, says whether another optimizer already ended the step, so that what this one reports (its loss, say) belongs to the step just recorded; it is False for the lead, with manual steps, a scaler or `ends_step=`, and before the first step.
- **`non_finite` and overflowed statistics.** `non_finite` covers identified backward losses, layer outputs and gradient norms. A `mean` or `std` that reads `inf` or `nan` beside a finite `abs_max` large enough to overflow the sum is named in a `not_checked` entry `layer_overflow`, not raised, and the run reads `degraded`.
- **Under `torch.compile`, a tensor subclass is not read.** A router's output or a watched block's output whose type is neither `torch.Tensor` nor `nn.Parameter` is refused in compiled code, by name.
- **Register your own forward hooks before `tensorquill.init`.**
- **A fault that goes away under full capture is not gone.** Instrumentation changes timing and load.

## What is not built or not verified

[VERIFICATION.md](VERIFICATION.md) lists what has been run and on what. Not built, or not verified:

- **PyTorch only.** JAX, TensorFlow and other frameworks are not supported.
- **Reinforcement learning is untested.** No RL loop has been run with TensorQuill.
- **Scale.** The multi-GPU checks ran on two and on four GPUs on one node. More than four GPUs and several nodes have not run, nor has Apple MPS beyond the logged scalars.
- **Streaming.** We have yet to verify streaming from more than two ranks in real training processes at once, to a remote server or from a GPU job.
- **Detectors on the server's Parquet.** The reader requires a local path.
- **The agent loop has not met an agent.** The MCP server has been driven by a scripted client only, and the trigger by a local script and a local HTTP server.
- **Replay** of a flagged batch is not built.
- **Detector thresholds are untuned.**
- **Pinned transfers.** When the session's buffers are on CUDA, the writer waits for each block's transfer by default. `init(pinned_flush=False)` uses blocking copies with the same records. The run manifest records `capture.pinned_flush_requested` (`"default"`, `true` or `false`) and the resolved switch in both `capture.pinned_flush_resolved` and `pinned_flush`. Check `session.pinned_flush` for the current state. If pinned transfers fail, TensorQuill warns once and switches to blocking copies. A known fallback adds `pinned_flush_fallback: true` to that attempt’s rank end or stop marker and its streamed end. A missing observation gives no proof of a successful pinned transfer. Probes and tensors on another device can still block the training thread.
- **CUDA graphs on Granite.** `mode="reduce-overhead"` is verified only on the toy model.

## Develop

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.14.1' -e './sdk[dev]'
cd sdk
../.venv/bin/python -m pytest
../.venv/bin/python examples/toy_moe.py
```

That environment skips the Lightning, Hugging Face, Accelerate and streaming tests. Before committing a change to an integration or to streaming, run the tests with the extras installed and the server built, as CI does. The ingest server needs a Rust toolchain:

```sh
cargo test --manifest-path server/Cargo.toml
```

On a CUDA machine, run the GPU check. It fails on any graph break, recompile or CUDA-graph skip, and then reports the time per step with and without capture:

```sh
python examples/gpu_check.py --dim 1024 --blocks 8 --batch 4096
```

## License

TensorQuill is licensed under the [MIT License](LICENSE-MIT).

## No telemetry

The SDK sends no usage statistics, update checks or crash reports. Its only network traffic is the opt-in Arrow Flight sender, which is off unless you set `endpoint=` or `TENSORQUILL_ENDPOINT`, and which connects only to that address. `tensorquill-server` listens on the address you give it and writes to the store you configure.
