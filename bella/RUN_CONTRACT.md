# BELLA II run contract

Constraints of the CEDIA testbed, confirmed 2026-10-30, and the checks that enforce each one. All
paths are relative to `bella/`. `run.sh` runs every check marked `contract` (`pytest -m contract`,
CPU) on the node before every real run and exits 3 unless all pass. A test that cannot run on the node (no bwrap
there, a file the bundle does not ship) skips there with one of gate.py's NODE_SKIPS reasons, which the gate counts on
its pass line; any other skip fails it. Before that, and before any
bundle file is sourced, the image interpreter `image.toml` pins checks that the bundle is exactly
what its BUNDLE.json lists; it also checks the session venv (`gate.py verify-site`) and the node
(`node_check.py`), so a replaced venv interpreter never vouches for itself. A dry run checks the
bundle against its BUNDLE.json too, before sourcing anything, and fixes `dry` read-only before
that, so no line in a bundle file decides whether the check ran or turns a dry run into a real one
(an uncut checkout, which has no BUNDLE.json, is not checked; it says so). run.sh logs a start
line, the result and the sha256 of BUNDLE.json to the encrypted `commands.log.age`; `pack.py
unpack` refuses a log with any line not `timestamp TAB message`, any line naming a failed gate, or a
pass that does not directly follow its own start line. run.sh's first lines exit 3 when `BASH_ENV`,
`ENV` or `LD_PRELOAD` is set. A real run then re-executes run.sh, as an exec (the launcher's pid is the run.sh
that forwards stop signals; one that stands in for `builtin` makes it exit 3), under `env -i` with a fixed list of
variables (`_bella_keep` in run.sh) and exits 3 if an exported function, an `LD_*` or any other
inherited name survives, or if a function other than run.sh's and env.sh's own is defined after
env.sh; it keeps `CUDA_VISIBLE_DEVICES`/`NVIDIA_VISIBLE_DEVICES` only as lists of GPU indices,
UUIDs, `all`, `none` or `void`, matched as whole values with no control character, and
`LD_LIBRARY_PATH` only as system GPU library dirs. launch.py
starts run.sh in its own process group, which every stop signal it receives goes to, and returns
only once that group is empty: run.sh's output filters reach EOF after run.sh exits, so its reaping is not the group's
end; a group still alive 10 s on is SIGKILLed and named in the cell (`launch.GROUP_GRACE_S`). A kernel SIGKILL
reaches no handler, but the run does not outlive its reader: run.sh's output filters
(`redact.py --supervise`) see the kernel's end of their pipe close (POLLERR, or EPIPE on a write), keep draining so
nothing dies of SIGPIPE past its EXIT trap, and send the group SIGTERM once; the stage checkpoints at its next step
boundary and exits 143, and run.sh prints `run: reader gone: kernel died; ... (refuse:reader-gone)` to whatever still
reads its stderr, logs `reader gone: kernel died; run stopped with exit N, checkpointed, sealed and wiped by run.sh` to
the encrypted commands log, seals and wipes the job key. A watchdog the filter starts in a session of its own, outside
the group, SIGKILLs the group if it is still there 90 s after the reader died, then in run.sh's order logs the reason,
closes the launch receipt (exit 137, `stop_reason` reader-gone; run.sh's own seal records 143 and the same reason),
seals so pack.py's index covers the receipt, and wipes in run.sh's place (`tests/test_sigterm.py::test_reader_death_mid_step_checkpoints_seals_wipes_and_ends_the_group_then_a_relaunch_resumes`,
`tests/test_sigterm.py::test_reader_death_under_a_stage_that_ignores_sigterm_is_killed_at_the_deadline_then_sealed_and_wiped`).
A job with no supervisor never holds the GPU past that. Before it decrypts, writes or stages anything, and before its EXIT
trap is set, run.sh takes an exclusive flock on `<shm>/clara-<job>/run.lock` (runlock.py), recording its pid and process
group; every process of the run inherits the fd, so the kernel releases it only when the last of them is gone, and a
lock file whose holder died blocks nothing. While it is held, a launch of the same job refuses, launch.py's before the
preflight, any key prompt, paste or decrypt and run.sh's own before its first decrypt, with one line naming the live
group, `(refuse:job-live)`, exit 8; the Stop step's `crypto.py wipe-job` refuses to wipe under it, preflight
`--after-wipe` reports it, and launch.py's reaper skips its dir: a second launch beside a live kernel's run, or one
started within the reader-gone stop's 90 s. Nothing stops it on a relaunch: the one way is the
operator's `crypto.py stop-job` (TESTBED.md steps 12 and 22): SIGTERM to the group, up to 90 s, SIGKILL only after,
then the group must be gone and the newest checkpoint is decrypted in memory with the job key, or the line says it
does not (`tests/test_sigterm.py::test_a_second_launch_beside_a_live_kernels_run_refuses_until_stop_job_then_a_fresh_launch_resumes`,
`tests/test_sigterm.py::test_a_dead_holders_stale_lock_does_not_block_and_a_live_one_does`,
`tests/test_sigterm.py::test_stop_steps_refuse_a_live_run_and_stop_job_kills_after_the_grace`,
`tests/test_sigterm.py::test_the_output_filter_outlives_its_reader`,
`tests/test_launcher.py::test_run_1_with_a_live_run_of_the_job_refuses_before_the_preflight_and_any_key`). launch.py
starts run.sh with the same list on every run, dry or real (a dry run adds `_bella_dry_keep`: the
interpreter and the drill's paths), so no exported function reaches bash through it. These do not skip the gate: inherited variables, exported shell
functions and options, an inherited interpreter, `CLARA_VENV` or `CLARA_CACHE`, files planted in the
bundle (env.sh included), and a session venv whose `_bella_image.pth`, `pyvenv.cfg`, `bin/` or
interpreter differs from what `session_setup.sh` recorded
(`tests/test_runsh_gate.py::test_runsh_refuses_until_suite_passes`,
`tests/test_runsh_gate.py::test_inherited_environment_never_skips_gate`,
`tests/test_runsh_gate.py::test_session_venv_held_to_its_record`,
`tests/test_runsh_gate.py::test_env_sh_plant_never_neuters_exits`,
`tests/test_runsh_gate.py::test_replaced_venv_interpreter_refused`,
`tests/test_runsh_gate.py::test_code_loading_variables_refused_first`,
`tests/test_runsh_gate.py::test_env_sh_plant_cannot_skip_bundle_check`,
`tests/test_runsh_gate.py::test_device_list_with_newline_or_control_refused`,
`tests/test_runsh_gate.py::test_launch_never_passes_exported_functions`,
`tests/test_runsh_gate.py::test_launch_env_is_exactly_the_keep_list`,
`tests/test_runsh_gate.py::test_device_list_with_non_ascii_digits_refused` (value checks run under
`LC_ALL=C` with spelled-out ranges), `tests/test_runsh_gate.py::test_value_checks_run_in_the_c_locale`,
`tests/test_runsh_gate.py::test_real_run_without_bundle_json_refuses_before_env_sh` and the other
tests in that file).

Time scale: a contended node runs the suite slower with nothing wrong (testbed, Nov 2026: 5,970 s against ~1,345 s,
count 256, affinity 4, load 587 from other users' jobs; launch.py logs that `preflight cpu` line on every launch).
env.sh sizes OMP/MKL/OPENBLAS thread pools to the session's affinity, and before pytest `gate.py run` times the shape
of the tests that hit their guards: four interpreters import torch and transformers, build the dry-run jobs' tiny
Gemma-2 and, started together, each run 40 forward, backward and AdamW steps on one torch thread (imports
untimed). The mean against the operator host's time, clamped to 1-4x, goes to the suite as `BELLA_TEST_TIME_SCALE` (`gate: time
scale <x> ...`); without torch the gate times a plain loop instead and its line says so. It only stretches the
suite's hang guards, the subprocess, wait and finish timeouts that go through `tests/bella_testlib.py`'s `T()`; no
assertion, time limit the contract states, or test selection changes with it, and a node more than 4x slow still
fails on its guards. The suite's own nested `gate.py run`s, on bundle copies `tests/bella_testlib.py` stamps, take
the outer scale instead of measuring again (`CALIBRATION_FIXED_SCALE`, `None` as shipped).

The scale is measured once, before pytest; contention that arrives later is not in it (testbed, Nov 2026: sw4's suite
took 3,145 s and sw8's 3,660 s against ~1,600 s, one and two `lora.py` subprocesses past their `T(300)` guards, with
the same bundle passing twice that day). So when every failure of the run is a hang guard, `gate.py run` reruns those
tests once more, alone, in one pytest process with the suite's options, at the 4x maximum, and passes only when every
one of them passes there with no skip or error (`gate: rerun N hang-guard timeouts alone at time scale 4.00:
pass|fail`, one `gate: rerun <test>: <result>` line per test, on stderr with the `gate: time scale` line). A hang guard
is a failure whose message starts with `subprocess.TimeoutExpired` or `AssertionError: timed out waiting for` (the
`T()` guards' own timeouts, `gate.HANG_GUARDS`); nothing else reruns. At most one rerun and at most 8 tests
(`gate.RERUN_MAX`): any other failure, an error, a skip, a required test not passed for another reason, more than 8
timeouts or a failed rerun refuses (`refuse:contract-suite`). No assertion, time limit the contract states, guard
value or the first run's test selection changes with it (`tests/test_gate_rerun.py`).

Out of scope: an attacker running as our uid on the node who rewrites both a checker and the record
it checks against (the bundle with BUNDLE.json, the venv with `bella-venv.json`), or the image
interpreter itself (its binary, stdlib or site-packages, trusted and not verified). The gate
protects against accidents, drift and the specific planted-file and inherited-variable cases above;
a rewritten bundle is detected at unpack on the operator host, the rest is not. A `BASH_ENV` file has already
been sourced by bash before run.sh's first line: run.sh refuses to continue, but that file's own
code has run. launch.py's environment, built from the keep list, is what keeps it from being
sourced at all on the normal path. The same holds for exported functions when bash run.sh is
started by hand: bash imports them before the first line, and one named `builtin`, `exec`, `set`
or any other builtin shadows it, so no check inside run.sh can be relied on there; run.sh's first
lines still stop the plain case, and launch.py, the only documented way to start a real run (README),
never passes one. Same class as `BASH_ENV`: out of scope. Code running as our uid on the node can
also write a stage token itself (THREAT_MODEL.md).

| # | Clause | Enforced by | Status |
|---|---|---|---|
| R1 | A long job prints a progress line into its notebook cell at least every 120 s (default 60 s), including while it checkpoints, encrypts, uploads, loads data or installs. `nohup`, `tmux` and silent cells count as idle and are culled after 45 min. | `heartbeat.py`; `launch.py` / `run.sh` refuse a long job without `HEARTBEAT = True` and a `Heartbeat`; `tests/test_heartbeat.py::test_heartbeat_interval`, `tests/test_heartbeat.py::test_heartbeat_covers_slow_install_scaled`, `tests/test_heartbeat.py::test_heartbeat_covers_slow_install` (real time, 125 s silent pip; `slow`, kept out of the per-run gate), `tests/test_heartbeat.py::test_long_job_without_heartbeat_refused`, `tests/test_heartbeat.py::test_relay_watchdog_speaks_for_a_silent_child` (launch.py speaks for a silent run.sh) | enforced |
| R2 | On SIGTERM the job writes an encrypted, resumable checkpoint and exits within 60 s. The platform sends SIGTERM, saves to remote store, then SIGKILLs after 90 s without warning; 90 s is the platform's hard bound, 60 s ours. The stop flag is checked between steps, so the bound needs short steps: a step, or an eval pass, longer than the grace cannot be interrupted and overruns it. Warns (`lora_smoke.py`) after a first step over 20 s (`--step-warn-seconds`), and warns at start when the resumed run's recorded steps took that long. | `crypto.StopFlag`, `lora_smoke.py`; `tests/test_sigterm.py::test_sigterm_checkpoint_under_60s` (dry-run model and a 100 MiB synthetic adapter state), `tests/test_sigterm.py::test_sigterm_mid_step_resumable_encrypted_checkpoint`, `tests/test_sigterm.py::test_group_sighup_checkpoints` (SIGHUP to the process group checkpoints the same way), `tests/test_sigterm.py::test_slow_steps_warn_at_resume_start` | enforced |
| R3 | Jobs are chunked to the attended window (`--max-minutes`, default 40) and resume from the last checkpoint with no manual step, bit for bit. Overnight unattended runs are not assumed; a run may be killed at any time (45 min idle, 48 h wall). | `lora_smoke.py` (exit 75 at a chunk end, checkpoints every `--ckpt-every` steps and `--ckpt-minutes`); `tests/test_chunk.py::test_chunk_resume_exact` (SIGKILL plus chunks vs an uninterrupted run: `torch.equal` on every adapter tensor, identical loss sequence). The CUDA RNG state is saved and restored only when a GPU is present, so its restore is checked only by a GPU run, not by the CPU suite); `tests/test_chunk.py::test_stale_temp_with_live_pid_does_not_block_resume` (a temp left under a reused pid never blocks a resume); launch.py's rerun margin counts what a rerun costs, the chunk, this session's last contract suite time (gate.py records it; 20 min without a record), 5 min for run 1 and the seal and 10 min for Stop, and run 1 refuses the seal line (`session-short`) under it (`tests/test_launcher.py::test_rerun_margin_is_chunk_suite_run1_and_stop_both_verdicts_at_the_boundary`, `tests/test_launcher.py::test_a_short_session_refuses_the_seal_line`) | enforced |
| R4 | Nothing over 100 MB and nothing unencrypted (checkpoints, adapters, logs, metrics, results) under the remote store-synced home. remote store drops files over 100 MB and saves only at session start and stop. | `preflight.py` before every run and before any push, allowlist in `pack-policy.toml`; `tests/test_preflight.py::test_preflight_rejects_large`, `tests/test_preflight.py::test_preflight_rejects_plaintext`, `tests/test_preflight.py::test_large_or_plaintext_file_in_home_fails`, `tests/test_preflight.py::test_launcher_outputs_and_metadata_checked` (the launcher notebook: its one cell, stream outputs of progress lines only, metadata keys `kernelspec` and `language_info`, no secret pattern, at most 64 KiB), `tests/test_preflight.py::test_launcher_raw_bytes_and_values_checked` (the bytes remote store receives: no duplicate key or `\u` escape, nbformat's canonical serialization, and allowlisted values for `kernelspec`, `language_info`, `execution_count`, cell `id` and `nbformat`), `tests/test_preflight.py::test_post_run_preflight_beats_chunk_exit` (a failed preflight after the run exits 6, never 75), `tests/test_preflight.py::test_readme_session_steps_leave_nothing_to_push`, `tests/test_preflight.py::test_prefixed_token_in_cell_id_or_progress_field_refused` (token patterns match anywhere in a word, and no cell id or progress-line field holds `hf_` or `AGE-SECRET-KEY` at any length), `tests/test_manifest.py::test_recased_age_identity_refused` (the age pattern is case-insensitive, as bech32 and pyrage are), `tests/test_manifest.py::test_age_prefix_refused_with_any_body` (the age prefix followed by any letter or digit is refused, Bech32 body or not), `tests/test_manifest.py::test_token_split_by_whitespace_refused` and `tests/test_manifest.py::test_joined_scan_leaves_prose_and_urls_alone` (token patterns also run on each file's text with all whitespace removed); `tests/test_manifest.py::test_no_false_positives_on_the_real_tree_and_bundles` keeps every scan clean on the real tree and bundles, `tests/test_manifest.py::test_token_split_by_continuation_or_format_char_refused` (the joined text also drops backslash-newline and format characters), `tests/test_preflight.py::test_launcher_progress_lines_are_ascii` (progress lines are ASCII; encoded or runtime-assembled secrets are not caught by any pattern scan, THREAT_MODEL.md), `tests/test_preflight.py::test_synced_home_committed_file_refused` (every tracked file of a git home is scanned, not only changed ones), `tests/test_preflight.py::test_synced_home_admits_only_age_cleared_launcher_and_bundle_files` (under the synced home only age files, the launcher with cleared outputs, bundle files at their BUNDLE.json hashes and the home's `.gitignore`; run.sh's own checks pass `--live`, which also admits the running cell's progress lines, its exit-line log block and the sealed paste, each secret-scanned), `tests/test_preflight.py::test_sealed_slot_is_admitted_live_and_refused_at_stop` (the launcher's `BELLA_SEALED` slot: one age-armored file admitted under `--live` while the run reads it, refused at the Stop check until TESTBED.md step 23 clears it; a clear blob, an identity or anything but age armor refused either way), `tests/test_preflight.py::test_post_paste_launcher_live_and_refused_at_stop_until_step_23` (`--after-wipe` refuses a filled slot, the exit-line log block and a checkpoint holding the paste, and reports 0 problems after step 23; `--live` admits all three, scanned) | enforced |
| R4-HF | Encrypted checkpoints go to a private Hugging Face repo (default `futuros/clara`), `.age` files only, token from the variable `CLARA_HF_TOKEN_ENV` names (default `HF_TOKEN`), never logged; `--resume-from hf` starts from the newest one. | `hub.py`, tested against a fake hub only: `tests/test_hub.py::test_hf_upload_token_from_env_not_logged`, `tests/test_hub.py::test_hub_uploads_age_files_only`, `tests/test_hub.py::test_hub_resume_from_newest_checkpoint`, `tests/test_hub.py::test_hub_refuses_magic_only_and_bad_length` | approved; awaiting repo and token |
| R5 | The session lib is rebuilt every session from the hash-locked requirements: Python 3.11, CUDA 12.4.1 runtime, wheels only, no compilers on the node, image packages never reinstalled. | `session_setup.sh`, `install.py` (`--require-hashes --only-binary=:all: --no-deps --no-cache-dir`, 900 s budget); `node_check.py` fails closed on Python, torch or a package hash; `tests/test_node_check.py::test_venv_skips_image_packages`, `tests/test_node_check.py::test_node_check_fails_closed`, `tests/test_node_check.py::test_session_setup_refuses_low_space_and_synced_tmp` (refuses before pip when the temp dir is short of space or synced), `tests/test_node_check.py::test_malformed_install_record_is_a_named_problem`; node_check's verdict runs under the image venv's own `bin/python` (it holds the image's torch; its base need not), held to the image interpreter's rules before the suite (`tests/test_runsh_gate.py::test_node_check_runs_under_the_image_venv_python_whose_base_has_no_torch`, not `contract`: it runs run.sh). Before any key entry, run 1 in a kernel checks that the kernel runs image.toml's `session_venv` (`kernel-python`: realpath of `sys.prefix` is the venv's, `sys.executable` is named in its `bin/` and resolves to its `bin/python`; TESTBED.md step 0's cell checks the same before the bundle, from a constant held to image.toml; `tests/test_kernel_python.py::test_run_1_in_a_kernel_on_another_interpreter_refuses_before_the_preflight_and_any_key`, `tests/test_kernel_python.py::test_the_cell_and_run_1_give_one_verdict_on_every_case`), then the node (`a100_check.py`): image packages at image.toml's pins (`image-drift`), tokenless hub, checkpoint-repo and PyPI reach, disk for the model, the venv and the checkpoints, the driver, the GPU, its memory and one bf16 step, each under its own timeout within 120 s (`tests/test_a100_check.py::test_image_drift_names_each_package_and_both_versions`, `tests/test_a100_check.py::test_driver_12_4_runs_a_12_8_build_and_11_8_refuses`, `tests/test_a100_check.py::test_disk_counts_the_model_the_venv_and_the_checkpoints_on_one_filesystem`, `tests/test_a100_check.py::test_the_hub_check_is_tokenless_with_hf_token_set`, `tests/test_a100_check.py::test_a_check_past_its_timeout_refuses_with_its_tag`, `tests/test_a100_check.py::test_checks_past_the_total_refuse_with_preflight_timeout`, `tests/test_launcher.py::test_run_1_runs_the_preflight_before_any_key_entry_and_a_failure_offers_no_seal_line`) | enforced |
| R6 | The platform assistant and the JupyterLab code assistant are off for the session and never read the repo or notebooks (their contents leave the testbed). Procedural, not a technical guarantee. | `assistant.py`, called by `launch.py` and `run.sh`: refuses on a detected assistant, and on every real run, unless `--assistant-disabled-confirmed` is passed; the flag is logged; `tests/test_assistant.py::test_assistant_override_flag_is_logged_via_run_sh`, `tests/test_assistant.py::test_assistant_override_is_flag_and_logged` | enforced |
| R7 | Encrypt at rest with keys off CEDIA: plaintext only in `/dev/shm` or process memory; no secret in any output. | `crypto.py`; `tests/test_plaintext_scan.py::test_plaintext_scan_after_sigterm_run_sh`, `tests/test_plaintext_scan.py::test_plaintext_scan_after_sigterm`, `tests/test_crypto.py::test_enc_roundtrip_and_no_key_on_disk`, `tests/test_crypto.py::test_enc_plaintext_only_in_shm`, `tests/test_redaction.py::test_no_secrets_in_logs`, `tests/test_crypto.py::test_age_structure_checked` (an age file is the full header and a payload length age's chunking allows, not just the magic line), `tests/test_plaintext_scan.py::test_r7_fixture_allowlist_is_path_exact` (the scan exempts log-like test fixtures only at their exact bundle path), `tests/test_plaintext_scan.py::test_real_layout_home_holds_no_plaintext_of_ours` (the real layout, CLARA_OUT under `$HOME/.cache/clara`: after a SIGTERMed and a normal run every file under `$HOME` is ciphertext, the recorded venv, a locked wheel, a pinned HF revision, the bundle or allowlisted cleartext; the job's tmpfs dir is 0700 while alive and gone after each exit). Keys: the operator recipient is in the bundle and no private key is (`tests/test_keys.py::test_recipient_is_the_operator_recipient`, `tests/test_keys.py::test_recipient_bech32_matches_pyrage`, `tests/test_keys.py::test_recipient_placeholder_or_malformed_fails_bundle_gate` (manifest.py check and bundle refuse, gate.py verify-bundle exits 8), `tests/test_keys.py::test_secret_key_material_fails_manifest_and_bundle_gate` (an age identity, a private key block, `HF_TOKEN` set to a value, a file named like an age identity: manifest.py refuses, verify-bundle exits 3), `tests/test_keys.py::test_secret_key_material_in_bundle_json_fails_gate`, `tests/test_keys.py::test_secret_not_key_material_passes`, `tests/test_keys.py::test_secret_split_by_non_ascii_or_control_refused` and `tests/test_keys.py::test_secret_split_inside_prefix_reported_at_its_line` (the raw text line by line, then its printable-ASCII projection: a token split by any control or non-ASCII character is refused), `tests/test_keys.py::test_secret_hf_token_assignment_forms_refused` (`$'v'`, `$"v"`, `+=`, backslash-newline), `tests/test_keys.py::test_secret_hf_token_split_keyword_refused_like_raw` (junk inside the keyword hides no assignment the raw rule refuses), `tests/test_keys.py::test_secret_only_exact_recipient_path_exempt`, `tests/test_keys.py::test_secret_scan_real_tree_clean`); key entry is one hidden paste of a versioned blob (`tests/test_blob.py::test_key_entry_blob_round_trip`, `tests/test_blob.py::test_key_entry_make_blob_refuses_file_or_pipe_stdout`, `tests/test_blob.py::test_key_entry_malformed_blob_exits_5_without_echo` (exit 5 before any stage, no part of the blob in the output), `tests/test_blob.py::test_key_entry_places_key_on_tmpfs_and_token_on_a_pipe`, `tests/test_blob.py::test_key_entry_job_key_wiped_on_normal_exit`, `tests/test_blob.py::test_key_entry_job_key_wiped_when_run_sh_fails`, `tests/test_blob.py::test_key_entry_job_key_wiped_on_sigterm_to_launcher` (0600 in a 0700 tmpfs dir, gone after every exit), `tests/test_blob.py::test_key_entry_token_in_no_cmdline_or_environ_of_a_real_run`, `tests/test_blob.py::test_key_entry_job_reads_token_pipe_once_into_memory_only`, `tests/test_blob.py::test_key_entry_lora_gets_token_from_pipe_for_the_hub` (the token travels over a pipe, never in an argv or an exec'd environment), `tests/test_blob.py::test_key_entry_emit_job_key_stdout_rule`, `tests/test_blob.py::test_key_entry_emit_job_key_keeps_the_key_wrapped_at_rest`); on the testbed the blob arrives as a sealed paste, an age file to an X25519 key that exists only in the launcher kernel's memory for one open, on the image's cryptography 50.x (`tests/test_sealed.py::test_make_blob_seal_opens_in_sealed_and_binds_job_and_key`, `tests/test_sealed.py::test_wrong_key_tampering_and_truncation_are_refused_without_echo`, `tests/test_sealed.py::test_runtime_is_the_images_cryptography_series`) | enforced |

## Opt-in: terminal launch (`launch.py --terminal`)

R1 above is the contract: a long job's heartbeat goes into its notebook cell. This section covers one exception, the
fallback of TESTBED.md ("Fallback: terminal launch"), for a server that offers terminals. The testbed does not
(`terminals no`, measured 2026-11-02 06:07Z), so there it is not a plan; the job runs attached to the launcher cell
with its heartbeat, keyed by the sealed paste. launch.py then runs in a JupyterLab Terminal of the same session, by hand, with
`--terminal`; without that flag nothing here applies and the cell path is unchanged.

- The job runs attached to the terminal's pty, not to a cell, and prints there what it would print in the cell, the
  same progress lines plus the whole launch log, at least every 60 s (`heartbeat.INTERVAL`; launch.py's relay
  speaks for a silent run.sh). Nothing the terminal shows is saved in the notebook.
- **Unmeasured: whether CEDIA's idle cull counts terminal output as activity.** A terminal is not a silent cell,
  `nohup` or `tmux`, but no session has measured it. jupyter_server's terminal handler records
  `terminal_last_activity` on every websocket message to or from the terminal page
  (https://github.com/jupyter-server/jupyter_server_terminals/blob/main/jupyter_server_terminals/handlers.py), and
  the server's `last_activity` counts every `*_last_activity` setting
  (https://github.com/jupyter-server/jupyter_server/blob/main/jupyter_server/serverapp.py); so terminal output
  counts on the server only while a browser tab holds that terminal open. Which signal CEDIA's culler reads is not
  known. The question is put to the maintainer; until a session answers it, the terminal launch is a fallback, the tab
  stays open and the operator stops at the first sign of a cull.
- The key entry is `getpass` on the terminal (echo off); `--terminal` is refused (exit 5, before key entry) without a
  terminal on stdin and in a kernel, the job is the config's (`jobs/<job>.toml` of the bundle; another config or
  another `BELLA_JOB` is refused), and the flag never reaches run.sh. Checked by
  `tests/test_launcher_terminal.py::test_terminal_launch_on_a_pty_resumes_at_150_and_the_blob_is_never_seen` (the
  the testbed guide's command typed into an interactive bash on a real pty, a dry run to `resumed from step 150`, the canary
  blob in no transcript, argv, environment, file or shell history),
  `tests/test_launcher_terminal.py::test_terminal_without_a_tty_exits_5_before_anything`,
  `tests/test_launcher_terminal.py::test_terminal_flag_in_a_kernel_exits_5_before_the_panel_and_key_entry`,
  `tests/test_launcher_terminal.py::test_a_kernel_launch_without_the_flag_still_takes_the_panel_path` and
  `tests/test_launcher_terminal.py::test_terminal_job_refusals`. Status: opt-in fallback; the cull is unmeasured.

## Checkpoint store

Encrypted artefacts over 100 MB need a store other than remote store. `hub.py` implements a private
Hugging Face repo that receives only `.age` files, with a token scoped to that repo and injected as
a platform secret, and refuses a repo that is not private. It was approved on 2026-10-31; the maintainer
creates the repo and the scoped token. Nothing here creates either, and no run pushes anywhere unless
`--hub` is given. Until the token is injected, checkpoints stay in `$CLARA_OUT` on the node and are lost at session end; jobs are sized so
that this costs at most one chunk.

## Jobs and host presets

| Job | Model | Host preset | Why |
|---|---|---|---|
| `lora-gemma-2-2b-dolly` | `google/gemma-2-2b`, 2.6B, fp32 safetensors | 16 GB | ran 844/844 on 2026-11-07: peak GPU 22.9 GB, host max RSS 15.25 GiB |
| `lora-gemma-4-12b-dolly` | `google/gemma-4-12B`, 12B, one 23.9 GB bf16 safetensors file | 16 GB, with the A100 | the custom 32 GB + GPU profile failed to start 3 of 3 times on 2026-11-08; 22.3 GiB of weights load mmapped straight to the GPU, so the gate counts 7.6 GiB of host (5.73 GiB overhead the first job measured plus the 1.88 GiB largest tensor), and the page cache of the download is dropped (below). It trained on this preset in CEDIA g12c (2026-11-08: step 1/844, 16.54 s/step) |
| `sft-gemma-4-e4b-gov` | `google/gemma-4-E4B-it`, 7.9B with its vision and audio towers, one 16.0 GB bf16 safetensors file | 16 GB, with the A100 | not yet run; estimate at 3584 tokens: GPU 19.8 of 38.0 GiB, host 11.0 GiB (5.73 GiB overhead plus the 5.25 GiB per-layer embedding, its largest tensor) |
| `sft-gemma-4-12b-gov` | `google/gemma-4-12B-it`, 12B, one 23.9 GB bf16 safetensors file | 16 GB, with the A100 | not yet run; estimate at 3584 tokens: GPU 29.2 of 38.0 GiB, host 7.6 GiB, as the 12B Dolly job but for the sequence length |
| `fidelity-gemma-4-e4b` | `google/gemma-4-E4B-it` in bf16, then its integer models (int8 weights on the GPU) | 16 GB, with the A100 | not yet run; estimate at 4,096 tokens: GPU 20.0 GiB (calibration binds), host 11.0 GiB (5.73 GiB overhead plus the 5.25 GiB per-layer embedding) |
| `fidelity-gemma-4-12b` | `google/gemma-4-12B-it` in bf16, then its integer models | 16 GB, with the A100 | not yet run; estimate at 4,096 tokens: GPU 31.9 GiB (calibration binds: 22.3 GiB of bf16 weights and 4.9 GiB of float64 k and v), host 7.6 GiB |

Chunks (R3). The first job runs in 40-min resumable chunks. The 12B job runs its whole epoch in one launch:
`checkpoint.chunk_minutes = 270` and its launcher passes `--max-minutes 270`. A launch costs ~45-57 min before step 1
on the testbed's node (contract suite ~25 min, node checks and `preflight --live` on the busy network filesystem ~25 min, load and
eval_before ~12 min), and a session cannot resume another session's run, so 40-min chunks (~145 steps at 16.5 s)
cannot reach 844 steps in an 8 h session; 844 x 16.54 s = 3.9 h plus the evals fits 270 min. A checkpoint is still
written every 10 min of wall clock (`every_minutes`), so a kill loses at most 10 min of training. launch.py's rerun
margin and run 1's session-short refusal are sized from the chunk the cell passes (`--max-minutes`, else 40): the
chunk, the suite (recorded, else 20 min), 5 min for run 1 and 10 min for Stop, so 305 min for the 12B launcher and 75
min for the first job's, as before. The 270-min launch is admitted at the start of an 8 h session and refused with less
than its need left (`tests/test_launcher.py::test_a_270_min_launch_is_accepted_at_the_start_of_an_8_h_session`,
`tests/test_launcher.py::test_a_270_min_launch_is_refused_when_less_than_its_need_is_left`,
`tests/test_launcher.py::test_run_1_sizes_the_session_short_refusal_from_the_cells_chunk`).

Run record on the hub. A session can end with no signal reaching the job (testbed, Nov 2026, sft-gemma-4-12b-gov:
trained to step 177, then gone with no SIGTERM; the hub held step-000023 ... step-000167 and no `record.json.age`, so
the next session could verify none of them and started at step 1). `lora.py` now uploads the encrypted run record on
the upload thread after every checkpoint upload that succeeds, listing only checkpoints already on the hub with their
ciphertext sha256 (`hub: uploaded record.json.age (newest step-NNNNNN.age)`); record uploads coalesce to the newest,
and the final record at exit still lists every checkpoint with its status. Resume still decrypts only a checkpoint
whose ciphertext matches the record. Drilled on CPU against a file store: SIGKILL right after step 10's record lands,
output dir and tmpfs wiped, the rerun fetches the record and step 10 from the store and ends on the uninterrupted
run's losses; step 10's store copy altered, it is refused and the rerun resumes at step 5
(`tests/test_lora_resume.py::test_sigkill_after_a_checkpoint_upload_resumes_from_the_hub_with_nothing_local`).

Final checkpoint on the hub (exit 14). A run can end exit 0 with its final checkpoint only on the node (the testbed
2026-11-24, sft-qwen3-5-9b-gov-v3: 312 of 312 steps, exit 0; the record listed 26 checkpoints, only step-000010.age
`uploaded`; the hub held that one and the record, the session's /tmp went with the rest, and its eval refused twice,
exit 8, `refuse:eval-adapter`). The cause was not visible from the operator host: the job's `hub:` lines went to its log only.
Now each upload attempt is bounded by `hub.attempt_bound` (60 s plus the file at 4 MiB/s: 175 s for 482 MB, which
has uploaded from the testbed in under 60 s); a stalled attempt is abandoned and counts as a retryable failure.
Retryable failures (`hub.retryable`: 400, 408, 409, 425, 429, 5xx, network errors, stalls) are tried again on the
eval job's schedule, `hub.UPLOAD_RETRY` (5, 15, 60, 180, 300 s); a refusal is not. At a normal end (0) and a chunk
end (75), finish() gives the uploads `--upload-wait` seconds (default 300): waits in progress are cut short and the
passes left follow `hub.FINAL_RETRY` (5, 15 s), a queued checkpoint with a newer one behind it is dropped so the
newest goes next, and if the newest checkpoint is still not on the hub, the main thread uploads it on `FINAL_RETRY`
within what is left. If it is still not there, the job exits **14** instead of 0 or 75, with one line naming the
checkpoint and the last failure: `hub: final checkpoint step-NNNNNN.age is not on the hub (<reason>); exit 14 instead
of 0, its local copy stands until the session ends (refuse:lora-upload)`. Its local copy is still sealed by run.sh;
rerunning the cell in the same session uploads it first (local-only checkpoints whose sha256 matches go up before
training) and ends as the epoch end would. No store (a dry run without `--hub`) never exits 14. SIGTERM (143) keeps
its grace: no main-thread upload. Every `hub:` line about a checkpoint (uploaded, a failed attempt, skipped, the
final one missing, uploads still running at exit) is printed to stdout and stderr; stderr's last lines are the log
block launch.py prints under a nonzero exit line, so the cause reaches the cell. The hub's record still lists only
checkpoints the hub holds until the final record. Checked against fake stores
(`tests/test_lora_upload.py::test_a_stalled_upload_is_abandoned_after_its_bound_and_retried`,
`tests/test_lora_upload.py::test_a_store_that_fails_twice_then_accepts_leaves_the_checkpoint_uploaded`,
`tests/test_lora_upload.py::test_the_end_of_a_run_cuts_a_wait_short_and_the_newest_goes_first`,
`tests/test_lora_upload.py::test_a_final_checkpoint_the_store_never_accepts_exits_14`,
`tests/test_lora_upload.py::test_a_chunk_end_whose_checkpoint_never_lands_exits_14_not_75`,
`tests/test_lora_upload.py::test_the_happy_path_ends_0_with_every_checkpoint_uploaded`).

Full repo (exit 14 or 12). A private repo over its storage limit answers every upload with a 4xx (testbed, Nov 2026,
futuros/clara, sft-qwen3-5-9b-gov-v3: a 400 for every checkpoint after step 10, retried silently for hours as a
transient 400). `hub.storage_full` names it: a 4xx whose message or body says "storage" and "limit"; it is not
retryable and `hub.reason` labels it `<code> storage-full`, never with the matched text. The uploader says once
`hub: upload of <name> refused: repo storage full; checkpoints stay local-only until space is freed` on stderr, a
progress line (`heartbeat.PROGRESS_RE`), so the cell shows it while the job runs and the exit line's log block repeats
it, and tries no upload for the rest of the run. `lora.py` trains on and
exits 14 with `hub: final checkpoint ... is not on the hub (400 storage-full)`; `eval_job.py` treats it as a refusal
and exits 12 at its next item. Freeing space on the hub and rerunning in the same session uploads the local copies.
Checked against fake stores (`tests/test_hub.py::test_a_full_repo_is_storage_full_not_retried_and_labelled`,
`tests/test_hub.py::test_storage_full_needs_a_4xx_and_both_words`,
`tests/test_lora_upload.py::test_a_full_repo_is_said_once_and_no_upload_is_tried_after_it`,
`tests/test_lora_upload.py::test_the_eval_uploads_stop_at_a_full_repo_and_say_so_once`,
`tests/test_lora_upload.py::test_a_job_whose_repo_fills_up_says_so_once_and_exits_14`,
`tests/test_heartbeat_content.py::test_the_storage_full_line_is_a_progress_line_for_uploaded_names_only`).

Measured on CEDIA g12c (2026-11-08, 16 GB preset, decrypted run record, steps 1-102): eval_before 2.0117, mean 16.429
s/step (844 steps: 3.85 h), `max_memory_allocated` 29,216,415,232 B (27.21 GiB) and `max_memory_reserved`
31,916,556,288 B (29.72 GiB) against the GPU estimate's 26.4 GiB, and `host_max_rss_after_load_bytes` =
`host_max_rss_after_train_bytes` = 16,480,055,296 B (15.35 GiB) against the host estimate's 7.6 GiB. The host figure is
ru_maxrss, a high-water mark, and the mmapped safetensors pages count in RSS while mapped; the run survived because
they are clean and reclaimable. Each chunk entry now also records `host_rss_after_load_bytes`, the current RSS
(VmRSS) read right after the post-load page drop, so the next run shows what the drop leaves. Neither gate is
loosened: the GPU's 29.72 GiB reserved is under the device's 38 GiB allowed, and the host estimate bounds the
anonymous memory a load needs, not reclaimable mapped pages.

Page cache. On the node, the slurm cgroup (v1, 16 GiB) charges to the job the page cache of files written to the network filesystem
home. Launch 1 of CEDIA g12b was OOM-killed (exit 137) 2 min into the load, with 2.7 GB of model.safetensors
downloaded through hf_xet. Measured there: a plain-HTTP download raised cgroup usage 1:1 with bytes written (13.76 GiB at
15.9 GB, process RSS 0.09 GiB), `posix_fadvise(POSIX_FADV_DONTNEED)` on the blob files took it from 13.77 to 0.39 GiB,
and a download dropping every 10 s stayed near 2.2 GiB. So `lora.py` sets `HF_HUB_DISABLE_XET=1` before
huggingface_hub is imported, downloads the pinned snapshot's model files (`*.json`, `*.safetensors`, `*.model`,
`*.jinja`) over plain HTTP, and loads the tokenizer and weights from it. A `PageDropper` drops the page cache of
exactly that model's blob files (named by the hub's file metadata at the pin, under the HF hub cache, no symlink
followed) every 10 s while it downloads and loads, and once more with the weights loaded
(`tests/test_lora_load.py::test_the_drop_advises_dontneed_on_exactly_the_pinned_models_blob_files`). Without
`os.posix_fadvise` it is a no-op with a note. On CUDA `lora.py` loads the weights from the safetensors straight to
the GPU in bf16 (`device_map`), never a whole host copy first, and records `host_max_rss_after_load_bytes`,
`host_max_rss_after_train_bytes` and `host_rss_after_load_bytes` in every chunk entry of the run record. Before the checkpoint store, the data, the
tokenizer or the weights are fetched (config.json only), the memory gate refuses with exit 2 `(refuse:memory)` when
the GPU estimate exceeds the device's memory less 2 GiB, or that host overhead plus the largest single tensor (the one
staged on the host on its way to the device; off CUDA, the whole host copy) exceeds MemAvailable less 2 GiB
(`tests/test_lora_memory.py::test_gate_runs_before_the_checkpoint_store_data_tokenizer_and_weights`). The mmapped
safetensors pages are file-backed and reclaimable, so the shard is not counted. The 12B job's estimate is 26.4 GiB on
the GPU and 7.6 GiB on the host, under the 16 GiB cgroup less 2 GiB. The gate reads MemAvailable from /proc/meminfo, which in a cgroup may report the node rather than the job's limit (`tests/test_lora_memory.py::test_gate_passes_both_shipped_jobs_on_a_40_gib_gpu`). Its loss
is a chunked cross-entropy (`train.loss_chunk_tokens`), equal to the model's own within 1e-5 relative
(`tests/test_lora_memory.py::test_chunked_loss_and_gradient_equal_the_models_own`); at micro-batch 1 and 1024 tokens one
chunk is the whole sequence, so the gain is that no unchunked softcap and upcast copies of the 262k-vocabulary logits
exist, not a smaller logits term.

### Governance SFT jobs (`sft-gemma-4-e4b-gov`, `sft-gemma-4-12b-gov`)

LoRA r 16 on the language model's q, k, v, o, gate, up and down projections (`[lora] target_within =
"model.language_model"`): Gemma 4's vision and audio towers name their own projections, as `Gemma4ClippableLinear`
wrappers that PEFT refuses, so a bare list of names would reach them
(`tests/test_lora_data.py::test_target_within_wraps_the_language_model_only_and_counts_what_peft_wraps`). The E4B is
the model to ship, the 12B the reference and later teacher; both share data, LoRA and schedule (lr 1e-4, cosine,
warmup 3%, one epoch, micro-batch 1 x 16, max_seq_len 3584, loss chunk 1024, a checkpoint every 10 min, one 270-min
launch).

Data: `[data] format = "gemma4-it-spans"`, training/'s governance set rendered in the model's own chat template
(training-gemma-template-v0): per item `text`, `assistant_spans` (`[start, end)` character spans of the assistant tool
calls and answers), `licences`, `sources`. A token is trained on only when its characters lie inside one span; the
template's BOS, system, user and tool-result tokens, padding, and any token across a span edge are -100 (the last
counted in the data line) (`tests/test_lora_data.py::test_hf_tokens_are_trained_exactly_inside_the_spans_and_the_templates_bos_is_not_doubled`).
An item longer than max_seq_len is dropped and counted unless the cut falls after its last span, so no item is
trained in part (`tests/test_lora_data.py::test_a_cut_inside_a_span_drops_the_item_and_a_cut_after_the_last_span_keeps_it`).
The train file is used whole; eval_before and eval_after read the dev file's first `eval_items` (200), with the same
masking. Both files come from the private checkpoint repo (`[data] repo_type = "model"`) at a pinned commit, with the
hub token, and are checked against their sha256 before parsing (a config without `repo_type` reads a dataset repo,
as the Dolly jobs do); an item with a licence off `allowed_licences` (CC-BY-4.0, CC-BY-SA-4.0) refuses the run
(`tests/test_lora_data.py::test_the_data_files_are_read_with_the_token_after_their_sha256_and_licences_pass`). Until
the maintainer uploads the build and fills `[data]` id, revision, file, sha256, dev_file, dev_sha256 and url, each
holds `TODO-maintainer` and `lora.py` refuses the config by name (exit 2); `keys/jobs/<job>.recipient` is absent
until the maintainer makes the job key, and the bound job refuses before any download (exit 8).

Licence labels: the data is World Bank WGI (CC BY-4.0) and V-Dem v16 (CC BY-SA-4.0; Coppedge et al. 2026, doi
10.23696/vdemds26). Every adapter output carries the licences of the items it trained on and, with a share-alike
item among them, `adapter_licence = CC-BY-SA-4.0` (`tests/test_lora_data.py::test_spans_dry_run_resumes_across_a_chunk_boundary_to_the_uninterrupted_run`).
The adapter is also a Derivative Work of the Apache-2.0 base; it stays age-encrypted and private.

Resume across a chunk boundary with this format equals the uninterrupted run on CPU (same losses, evals and
adapter, `tests/test_lora_data.py::test_spans_dry_run_resumes_across_a_chunk_boundary_to_the_uninterrupted_run`).
Dolly jobs are unchanged: their config fingerprints and run record keys match main at 7080242
(`tests/test_lora_config.py::test_dolly_fingerprints_are_unchanged_by_the_spans_format`,
`tests/test_lora_config.py::test_dolly_run_record_is_unchanged_by_the_spans_format`).

The estimates are not measurements. At 1024 tokens the 12B Dolly run allocated 27.21 GiB against an estimate of
26.4 (reserved 29.72); at 3584 the activation terms grow about 3.5x, so watch `max_memory_allocated` at step 25 of the
first run of each job (`tests/test_lora_memory.py::test_gov_job_fits_a_40_gib_gpu_and_a_16_gb_host_at_3584_tokens`).

### Eval job (`eval-gemma-4-e4b-gov`)

`eval_job.py` runs the agent harness of evals/agent/ (paper claims C11-C16) on the A100: agent.run's loop, training's
tools, executors and reward components, the core LP/MILP solver and agent.report's bootstrap intervals, all imported
unchanged. run.sh's lora stage reaches it (lora_smoke.py hands a config with an `[eval]` section to it instead of to
lora.py), so the stage token, the token pipe, the launch receipt and the record path (`$CLARA_OUT/lora/<job>/`) are
lora's. The model is the SFT job's base at its pin, loaded as lora.py loads it (plain HTTP under page-cache drops,
straight to the GPU in bf16); decoding is greedy, at most 6 model turns per item and 1024 new tokens per turn.
Conditions run in config order: `closed-book-base` (no tool declarations; any call returns an error), `tools-base`,
`tools-base-k9` (the base with tools and `shots = 9` in-context worked items), `tools-lora` (the base with the SFT
run's final LoRA adapter; base conditions after it run with the adapter disabled). The tools environment declares
the verticals its items contain (`agent.env.verticals_for`: `appraise_projects` for appraisal, `fiscal_scenarios` for
fiscal), as training and the local harness do, and the record and every transcript meta list them under `verticals`;
before 2026-11-22 it declared none, so earlier appraisal and fiscal scores are void.

Per-condition attention (`attn_implementation = "eager"|"sdpa"` on a condition, else `[model]`): on the testbed
2026-11-11 the 12B governance eval finished `closed-book-base` and `tools-base` (hub tools-base parts to step 596)
then OOMed on the first `tools-base-k9` item (`torch.OutOfMemoryError: Tried to allocate 3.59 GiB … 3.03 GiB is
free … 36.36 GiB in use` in `modeling_gemma4_unified.eager_attention_forward` during prefill): nine shots make a
several-thousand-token prompt and eager materialises the full attention matrix. The E4B job ran all four under
eager. Only the 12B job's `tools-base-k9` sets `attn_implementation = "sdpa"`; transformers 5.19's Gemma4Unified
supports SDPA (`_supports_sdpa = True`) and does not pass an attention softcap into the interface (scaling 1.0), so
SDPA does not silently drop logit soft-capping. The job switches via `set_attn_implementation` for that condition and
back after. The global fingerprint omits the per-condition key (a hub record started without it resumes finished
conditions); each condition's `condition_sha256` / `attn_implementation` in the run record covers it, and a change to
any other transcript-shaping field still refuses as today. The record, transcript meta and report decoding carry
each condition's attention.

In-context shots (`shots = k` on a condition, evals/agent/shots.py): one train item per family in
`agent.shots.FAMILY_ORDER`, at most k, spliced as prior exchanges between the system turn and the question and
rendered by the item's own format; within a family the smallest `sha256("<seed>:<id>")` among items in the item's
language, else English, with `[eval] seed`. The pool is `[items.shots]`: training/'s train split of the same
gov-sft-v1 build at its own pinned revision of the checkpoint repo, held to its sha256 and row-checked as the split
files are, but as split `train` (a test-split, private or off-allowlist row refuses the job before the snapshot or
any model, exits 2 or 5). A pool row whose family is not in `FAMILY_ORDER` (training's `health`, which the eval
does not score) can never be a shot: it is dropped before selection, every other check still applies to it, and the
count per family goes into the run record (`shots.pool_skipped_families`, e.g. `{"health": 8}`) and each k-shot
condition's account; a row with no family string still refuses (testbed, Nov 2026: 8 `health` rows of the 5,000 refused
the whole job). `agent.shots.select` draws each condition's shots against every evaluated item of the run
and drops any candidate sharing an id, `params_sha256` or a cell with one; the chosen set is checked again
(`agent.shots.check`, snapshot roots too). The shots' account (k, seed, ids per language and their digest) goes into
the run record (`shots.conditions.<condition>`), the transcript's meta line and the fingerprint, so a resume draws
the same shots or refuses; each transcript row carries the ids it saw. The shots' targets are training/'s own
renderings (rule 2), never a model's output. `shots` with `adapter = true` is refused for now (exit 2).

Code: the bundle carries the harness as `evalpack/`, copied by manifest.py at cut time from the commit it cuts
(`EVALPACK_SOURCES`: evals/agent, evals/clara_evals, training/clara_train, core/clara_core, the five receipts modules
the snapshot builds on, and the data files they read by path: the WB and V-Dem snapshot manifests, the Gemma 4 template
pins, the metric registry's labels and core/schemas, whose budget input schema is the solve_budget tool's argument;
the testbed, Nov 2026 died without it, `refuse:eval-crash`). BUNDLE.json's `evalpack` records the commit, each file's repo path and sha256,
and their digest; gate.py's bundle check holds evalpack/ to that record and to BUNDLE.json's own listing before any
stage (exit 3), and eval_job.py again before its first import, which must resolve inside evalpack/. A copy rather than
an import from the repo, because the node gets only the bundle; generated at cut time rather than tracked under bella/,
so there is one source of each file and its hash comes from the same commit as the code that runs it. The harness
needs numpy (the image), highspy, jsonschema and jinja2: the last three are in requirements-bella.txt, hash-locked
with their closures (attrs, jsonschema-specifications, referencing, rpds-py; markupsafe) at the versions bella/uv.lock
resolves, so jinja2 left image.toml's pins. tests/test_eval_job.py holds every import of the packed files to the
stdlib, the pack itself, torch, transformers, peft, numpy, highspy or the lock, and the locked distributions'
Requires-Dist on the node to the lock or image.toml; clara_train's tokenizer helpers import tokenizers (an image
package install.py never shadows) only inside functions the job does not call. It also cuts the pack from HEAD and runs
one scripted solve_budget item on it alone (`python -I`, cwd outside the repo) under an audit hook that fails on any
path opened, listed or executed outside the pack, the item's inputs and the interpreter. The bench's manifest-check CLI
(evals/clara_evals/check.py) is left out of the pack (`EVALPACK_EXCLUDE`): it imports receipts' verifier, which is
not packed. A missing module still refuses by name before any download (exit 2, `refuse:eval-config`).

Data: the three held-out splits of training/'s gov-sft-v1 build (synthetic by our own code over World Bank WGI,
CC-BY-4.0, and V-Dem v16, CC-BY-SA-4.0) from the private checkpoint repo at a pinned revision, each file held to its
sha256, `max_items_per_split` items of each by `[items] sample = "stratified"` (`eval_job.stratified_sample`): every
family x lang stratum at its share of N by largest remainder (exact, and at least 1 per stratum when N is at least the
number of strata), within a stratum the items with the smallest `sha256("<sample_seed>:<split>:<id>")`, run in file
order. It is training's `--max-items` rule applied per split; the files are grouped by family, so their first 100
items held 3 of ~10 families (testbed, Nov 2026). The selected ids, their digest and the count per stratum go into the
run record (`items.<split>.sample`); the digest and counts also go into the fingerprint, so a resume with another
sample refuses. Before the harness reads a file every row must be its own
held-out split, with licences on `allowed_licences`, and not flagged `private` (any value but absent or false refuses
the job, exit 5, before any model is loaded). The snapshot is restored on the node from its manifests' pinned URLs by
training's own `fetch.restore`, or from `[items]` repo under `data/<prefix>/` at `[snapshot] revision` when set
(else `[items] revision`), a file kept only when its bytes hash to the pin, into `~/.cache/clara/eval/<job>/`
outside the synced tree, and each item's snapshot roots must equal that view's (agent.env.check). On the testbed
2026-11-12 04:32Z, eval-gemma-4-12b-gov on cut 11340aa refused with `eval: snapshot: 8 of the wb files did not
restore at their pinned sha256 (refuse:eval-config)` before any item; from the operator host at 04:35Z the World Bank API
returned 502 or empty bodies for 33 of the 47 pinned URLs,an outage on their side, not changed data. The 12B job
therefore uses `source = "repo"` with the pinned files on `futuros/clara` at revision
`3a6b8383157266602739d5be5bc6ec6c78ef80bf` under `data/gov-snapshot-v1/`. Transport is not identity: the global
fingerprint hashes `[snapshot]` in its urls form (`source = "urls"`, no `prefix` or `revision`) whatever the config
says, since every restored file is held to the manifest's sha256 either way. A urls config hashes exactly as before
the rule, so a resume of a hub run started under `source = "urls"` keeps its finished conditions; a change to the
manifests or `seed` still refuses. The real-question private set never goes to CEDIA (data rules 1 and 4).

Adapter: `runs/<adapter.run>/step-<adapter.step>.age` from the checkpoint repo, held to `[adapter] sha256` as
ciphertext, decrypted with this job's identity (the sealed blob's, never a key on disk) into the job's tmpfs scratch,
loaded and wiped there before anything else runs; a failed decryption wipes what it wrote. Its fingerprint must be
`adapter.config`'s and its tensors exactly that config's LoRA parameters (exit 8, `refuse:eval-adapter`).
When no condition after the first adapter condition runs the base without it (the shipped order), the adapter is
merged into the base weights on the GPU (peft `merge_and_unload`, `safe_merge`) and generation runs the plain model,
without the PEFT wrapper: on the testbed, Nov 2026 the wrapped model ran ~2.7 items/min against the base's ~9. The run
record's `adapter.merged` says which. On CPU in float32 merged and unmerged greedy transcripts are identical on the
fixture items and their logits agree to ~5e-7 (`tests/test_eval_job.py::test_merged_and_unmerged_adapters_give_the_same_greedy_transcripts`).
In bf16 on the GPU they are not bit-equal: the merged weight is `W + scale*B@A` rounded once to bf16, the unmerged
forward adds two bf16 products, so a rare argmax near-tie can go the other way and a transcript diverge from that
token on. Merged and unmerged runs are therefore different measurements: the flag is in the fingerprint, and a record
written under the other setting (or before this flag existed) refuses a resume (exit 2, `refuse:eval-fingerprint`).

Outputs, every one age-encrypted to the operator host and job recipients under `$CLARA_OUT/lora/<job>/`: progress parts
(`part-<condition>-<NNNNNN>.age`, the condition's transcript rows since its previous part, every 25 items or 5 min,
recorded with their ciphertext sha256 in `record.json.age`), `log.jsonl.age` (outcome, total, accuracy and seconds
per item), per finished condition `transcript-<condition>.jsonl.age` (agent.run's file: a meta line, then one row per
item), and when all are done `REPORT.md.age` and `summary.json.age` (agent.report). They carry CC-BY-SA-4.0
(V-Dem-derived values). All go to the checkpoint repo under `runs/<job>/`. Parts and transcripts are uploaded by one
background thread (`eval_job.Uploads`), one file at a time; files written meanwhile wait on disk, local-only in the
record, and go next in order, so the generating thread pays only the local write: encrypt, hash, record (9 ms at most
per part, 85 ms for 18 parts, against a store taking 1.5 s per upload:
`tests/test_eval_job.py::test_a_slow_store_does_not_hold_up_the_items`; the record's `sessions[].checkpoints` holds
the count, total and maximum seconds of every run). A background upload is tried in passes of six attempts, 5, 15,
60, 180 and 300 s apart (560 s), each failed attempt logged as `hub: upload of <name> failed (<reason>), attempt i of
6, next in <s> s`; the reason is the HTTP status, with Hugging Face's `X-Error-Code` when it is a bare word of 1-40
letters (`400 BadRequest`), or `network error, <class>`, and nothing else from the response. Only 400, 408, 409, 425,
429, 5xx and network errors are retried: a 400 has been transient (testbed, Nov 2026, eval-gemma-4-e4b-gov:
part-tools-base-000091 refused with 400 after three parts had landed, the record upload right after it accepted;
before this change that ended a session of over 4 hours after 94 items).
A file whose pass fails stays first in the queue, later files wait behind it (so no record reaches the hub before a
file it names), the eval goes on, and the next pass starts when the next file is put and once more at the end; the
upload line then reads `eval: upload retrying, <n> waiting`. 401, 403, 404, any other 4xx, a hub.py refusal and a
vanished local copy are tried once: that stops the thread, the job stops at its next item, writes the rows since the
last part as a local part, uploads the record from the main thread and exits 12 (`refuse:eval-upload` in the log;
`sessions[].upload_failed` names the file). At the end the queue is drained, then the report, the summary and the
record are uploaded from the main thread (three attempts, 5 s and 15 s apart); a file still local-only after the drain,
any of them missing, or the queue not drained within `--upload-wait`, turns exit 0 or 75 into 12 (143 stays 143, with
one attempt each inside the grace). Drilled on CPU with the waits patched out: a part refused with 400 three times
lands on its fourth attempt and the run ends 0 with every part on the hub
(`tests/test_eval_job.py::test_a_part_the_store_400s_three_times_lands_on_the_fourth_attempt_and_the_run_ends_0`).
A rerun first queues every local-only part and transcript whose ciphertext still matches the record. A kill, a chunk
end or an exit 12 resumes at the first item after the last part whose ciphertext matches the record, local copy first
and the hub's second, the parts reassembled in order; finished conditions are left as written. Drilled on CPU: a kill
between two parts resumes to the transcript rows of an uninterrupted run
(`tests/test_eval_job.py::test_a_kill_between_two_parts_resumes_to_the_rows_of_an_uninterrupted_run`).

One file the hub will not take no longer holds back the files behind it. On the testbed in Nov 2026, eval-gemma-4-e4b-gov,
cut bd2c06d: `part-tools-base-000256.age` got HTTP 400 (no `X-Error-Code`) on every attempt across 17 passes in two
processes while 25 other parts of the run landed; all four conditions finished (300/300 each), but 57 parts, the
transcripts, the summary and the report stayed local-only behind it and both runs ended 12. From the operator host, 32 random
age ciphertexts of the same size (all forced to the regular-file upload path) and random content under that exact name
all uploaded, so the refusal follows the file's exact bytes; a fresh encryption of the same rows gives other bytes. So a part whose second consecutive pass
fails too leaves the queue: `hub: <name> skipped after 2 failed passes (<reason>); later files go ahead`. It stays on
disk and local-only in the record with `upload_skipped: "<reason>"` (and in `sessions[].upload_skipped`), the hub
record still lists only what the hub holds, and the exit is unaffected: resume never needs it, since it continues after
the last part whose ciphertext matches locally or on the hub, and a rerun that resumes before it writes the part again
with new bytes. A transcript that fails two passes is handed to the end of the run (`hub: <name> left for the end of
the run after 2 failed passes (<reason>); later files go ahead`). At the end the transcripts so handed over, the report
and the summary are uploaded from the main thread; one still refused with a retryable status after its three attempts
is encrypted again from its plaintext in memory (a fresh age file key and nonce; no plaintext on disk), its sha256 in
the record follows at once, and it gets three more attempts: `hub: <name> re-encrypted after <reason>; new sha256
<first 12 hex>`. Passes of parts and transcripts that start after the end's drain use the 5 s and 15 s schedule,
and one still in its waits when the drain begins is woken and ends on that schedule (`hub: end of run; <name> gets 3
more attempt(s) in this pass`): a complete rerun queues a local-only part for a full 560 s pass seconds before the
drain, which would otherwise outlast `--upload-wait` and end 12 with the part never skipped. A rerun gives a part skipped before, and a transcript left
local-only, one attempt each before the same. The record and any other file keep the hold-first behaviour above.
Drilled on CPU with a store that refuses one part by name on every attempt (every other part, the transcripts, the
report, the summary and the record land, no record before a file it names, exit 0, a complete rerun tries the part
once and ends 0, and a rerun of a record without `upload_skipped`, with real waits and `--upload-wait 60`, skips it after
the drain wakes its pass and ends 0), one that refuses a transcript's first ciphertext by sha256 (re-encrypted, lands, the record's sha256
is the stored bytes', exit 0), and a SIGTERM after a skipped part with the output dir and tmpfs wiped (the rerun
resumes from the hub at the item after the last part it holds, to the rows of an uninterrupted run):
`tests/test_eval_job.py::test_a_part_the_store_refuses_forever_is_skipped_and_every_other_file_lands`,
`::test_a_transcript_ciphertext_the_store_refuses_is_encrypted_again_and_lands`,
`::test_a_kill_after_a_skipped_part_resumes_from_the_hub_with_nothing_local`,
`::test_drain_wakes_a_part_pass_in_its_waits_and_ends_it_on_the_short_schedule`.

After every file that reaches the store the upload thread uploads the run record too, listing only the parts and transcripts the store holds, so a
kill with no handler resumes from the hub; before, only the end of a run uploaded the record and a killed eval
restarted at item 1 in a new session. SIGKILL after tools-base's second part, nothing local: the rerun resumes at its
item 5 to the same rows, and at item 3 when that part's store copy is altered
(`tests/test_eval_job.py::test_a_sigkill_after_a_part_upload_resumes_from_the_hub_with_nothing_local`). The
fingerprint covers the config but `[checkpoint]` and per-condition `attn_implementation`, the evalpack digest, the
items and their sample, whether the adapter runs merged, and the k-shot conditions' shots, so a resume under other
code, items, shots or merge setting refuses (exit 2, `refuse:eval-fingerprint`). Per-condition attention is checked
via `conditions.<name>.condition_sha256` instead (legacy records without it count as the `[model]` default).

Heartbeat: the job's heartbeat line is the cell's fixed vocabulary (heartbeat.PROGRESS_RE), so each beat is followed
by a run-log line with the upload state, `eval: upload idle|uploading <s>s|retrying|failed, <n> waiting`: a stalled upload
shows beside the step it stalls. `phase=checkpoint` now covers only the local part write; the phase returns to `eval`
as soon as the part is queued (before, it stayed `checkpoint` until the next item finished, so the next item's
generation was counted as checkpoint time).
CPU drills: tests/test_eval_job.py (not contract tests: the dry run builds its items from training/'s fixtures, which
only a checkout holds).

Until the maintainer fills them, `[items] revision`, each split's `file` and `sha256`, and `[adapter] step` and
`sha256` hold `TODO-maintainer` and the job refuses by name (exit 2, `refuse:eval-config`); `[items]
max_items_per_split = 100` is a first sizing (assumed), to be set from the first chunk's seconds per item.

### Fidelity jobs (`fidelity-gemma-4-e4b`, `fidelity-gemma-4-12b`)

`fidelity_job.py` measures integer replay (training/INTMODEL.md) on the A100: per position, whether the pure-integer
Gemma 4 of `training/clara_train/intmodel` picks the bf16 model's greedy token, at weights / activations of 8/12 and
8/16 bits, with the bf16 top-1/top-2 margin of each position; and the integer prefill's cost beside bf16. run.sh's lora
stage reaches it (lora_smoke.py hands a `[fidelity]` config to it), so the stage token, the token pipe, the launch
receipt and the record path are lora's. The integer model's code is the bundle's evalpack/ (`training/clara_train`,
already in `EVALPACK_SOURCES`), held to BUNDLE.json before the first import and imported from there only.

What runs on the node: the base model only (no adapter), at the eval job's pin; the eval job's held-out split files,
sample rule and seed (34 items per split), snapshot and template, held and checked as the eval job holds them (a
private row exits 5, an off-list licence 2, before any model loads; `tests/test_fidelity_job.py::test_a_private_or_off_list_row_refuses_before_any_model_loads`).
Per item, the eval's `tools-base` first-turn prompt is rendered by the harness's own format and encoded by its HF
backend, the bf16 model generates up to 256 tokens greedily, and one prefill of prompt + reply gives the bf16 argmax
and margin at every position (the head applied in position chunks: no [T, vocab] logits whole). The integer models are
calibrated on the first 4 items' prompts through the float64 mirror of training's graph on the GPU and quantised per
row from the same bf16 tensors (each float matrix freed once quantised); the bf16 model is gone before the first
integer prefill. Integer weights stay on the GPU as int8 and are cast per matmul by ops.py's exact chunked-float64 rule;
attention runs in query-row blocks and the head in position x vocabulary blocks, so no [T, T] or [T, vocab] int64
tensor exists whole. The job's integer path is training's op for op: on the tiny E4B- and 12B-style models its
commitment equals `intmodel.quantize`'s and its tokens, logits and saturations equal `IntModel.forward` on the numpy
int64 reference, on torch and numpy, at 8/12 (int8 weights) and 16/16 (int16)
(`tests/test_fidelity_job.py::test_the_job_builds_and_runs_the_reference_integer_model_bit_for_bit`).

Determinism probe, once per run: the first item's first 64 tokens through the first integer model on torch-CPU
(chunked float64, 4 threads) and on CUDA; the pre-cap and capped logit integers must be identical (INTMODEL.md assumes,
without having verified, that cuBLAS DGEMM on the A100 qualifies). The result and both sides' sha256 go into the
record and the summary; a mismatch exits 13 (`refuse:fidelity-probe`) after every output is sealed and uploaded
(`tests/test_fidelity_job.py::test_a_cpu_cuda_mismatch_is_reported_and_exits_13_after_every_output_is_sealed`).

What leaves the node, all age-encrypted to the operator recipient and the job key pasted for the session (no bound
recipient: `[job] bound_recipient = false`; a resume in a later session needs the same key) before it is written:
`part-<phase>-NNNNNN.age` and `transcript-<phase>.jsonl.age` (per item: id, split, family, language, prompt length,
token ids, bf16 argmax and margin, timings; or the integer argmax, saturations per site and timing), `record.json.age`
(config and code identity, the sample, the snapshot roots, the calibration statistics, each integer model's
commitment, the probe, peaks per phase), `rows.jsonl.age` and `summary.json.age`. They go to the checkpoint repo under
`runs/<job>/` through `eval_job.Uploads`, with the eval job's retry, skip and resume rules; they carry CC-BY-SA-4.0
(the items' V-Dem-derived text, in token ids). Nothing else is written: no weights, integer or float, and no plaintext
outside the job's tmpfs scratch. A kill resumes at the item after the last part that matches the record, re-deriving
the integer models from the recorded calibration statistics; a commitment that differs from the record's refuses
(exit 2, `refuse:eval-fingerprint`). Drilled on CPU: SIGTERM after the third item of the bf16 phase and of the first
integer phase, each resumed to the uninterrupted run's summary and rows
(`tests/test_fidelity_job.py::test_a_killed_run_resumes_after_its_last_part_to_the_uninterrupted_summary_and_rows`).

Memory: `fidelity_job.memory_estimate` at `[fidelity] max_tokens` (4,096), the figure a100_check's gpu-memory check
adds its 4 GiB headroom to: E4B 20.0 GiB, 12B 31.9 GiB, both bound by calibration (the bf16 weights beside the float64
k and v training's graph keeps for every layer). The memory gate refuses before anything is fetched (exit 2,
`refuse:memory`). An item whose prompt plus `reply_tokens` exceeds `max_tokens` is skipped and listed in the summary.
(assumed) the tools-base prompts are under ~3,800 tokens; the first run's summary says how many were skipped.
CPU drills: tests/test_fidelity_job.py (not contract tests: the dry run builds its items from training/'s fixtures and
imports training's integer model from the checkout).

## GRPO (`grpo-gemma-4-e4b-gov`)

`bash bella/run.sh lora --config bella/jobs/grpo-gemma-4-e4b-gov.toml` runs `lora_smoke.py`, which hands a config
with a `[grpo]` section to `grpo_job.py`. One chunk is 270 minutes (`[checkpoint] chunk_minutes`; exit 75, rerun the
same command). The policy is the base with the SFT adapter merged and one new LoRA (dropout 0); generate leaves
that LoRA in place. Group members are rolled out one at a time, at most 6 turns, and the snapshot is loaded once
before the loop.

R2: one `generate` is the region that cannot see the stop flag, and it must finish inside 60 s. A generate over
20 s (`lora_smoke.STEP_WARN_S`) prints a warning. The flag is polled before each member and between turns, so a
member still in flight is redone; SIGTERM writes the last finished step and exits 143. Heartbeat phase is `train`
(interval 60 s, gap cap 120 s). Checkpoints every 20 steps or 10 minutes, plus the chunk end and SIGTERM, are
age-encrypted under the job vault; nothing cleartext is written under the synced home. Train rows only: a held-out
path in the config, or a row whose split is not `train`, refuses before the model loads (exit 2).

CPU drills: `tests/test_grpo_job.py` (not a contract test: the dry run builds its items from training/'s fixtures,
which a cut does not carry). The dry run is 2 steps on the tiny random model, group size 2, 8 new tokens.
