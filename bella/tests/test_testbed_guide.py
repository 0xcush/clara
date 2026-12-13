"""The testbed guide and the first-launch section of jobs/README.md keep the relaunch rule the launch path
depends on, and the numbered steps the code and the tests refer to."""

import re

import bella_testlib as lib


def _first_launch():
    text = (lib.BELLA / "jobs" / "README.md").read_text()
    return text[text.index("## First launch"):]


def _exit_rows(section):
    rows = {}
    for ln in section.splitlines():
        m = re.match(r"^\| (\d+) \|", ln)
        if m:
            rows[m.group(1)] = ln
    return rows


def test_exit_143_resumes_in_a_new_session_from_the_hub_checkpoint():
    row = _exit_rows(_first_launch())["143"]
    assert "Stop and record it" in row
    assert "rerun the same cell in a new session" in row
    assert "newest verified hub checkpoint" in row
    assert "Never restart from scratch" in row


def test_exit_75_continues_in_the_same_session_only():
    row = _exit_rows(_first_launch())["75"]
    assert "same session" in row
    assert "or a new one" not in row


def test_session_rules_cover_every_early_end_and_the_platform():
    section = _first_launch()
    rules = section[section.index("### Rules for the whole session"):section.index("### Start")]
    assert "resumes from the newest verified hub checkpoint" in rules
    for word in ("143", "kill", "cull", "doubt", "Platform UI only", "No tunnels", "keepalive"):
        assert word in rules, word


def test_start_names_the_profile_job_and_backoff():
    section = _first_launch()
    start = section[section.index("### Start"):section.index("### During the run")]
    for needle in ("**4 h**", "lora-gemma-2-2b-dolly", "10, 20 and", "40 min", "no other pilot user is waiting"):
        assert needle in start, needle
    pre = section[section.index("### Preconditions"):section.index("### Rules")]
    assert "make_blob.py new-job" in pre and "emit_job_key" not in pre
    assert "keys/jobs/lora-gemma-2-2b-dolly.recipient" in pre
    assert "READY" in pre


# TESTBED.md: the operator works from a committed guide. Code and tests refer to its numbered steps ("step 23"),
# so the numbers must stay unique and complete.
GUIDE = lib.BELLA / "TESTBED.md"


def _steps():
    text = GUIDE.read_text()
    steps, cur = [], None
    for ln in text.splitlines():
        if re.match(r"^\s*\d+\.\s", ln):
            cur = [ln]
            steps.append(cur)
        elif cur is not None and ln.startswith((" ", "\t")) and ln.strip():
            cur.append(ln)  # a step's continuation lines
        else:
            cur = None
    return ["\n".join(s) for s in steps]


def test_testbed_guide_exists_and_has_steps():
    assert GUIDE.is_file(), "bella/TESTBED.md is missing"
    assert len(_steps()) >= 15, len(_steps())


def test_step_numbers_are_unique_and_complete():
    """Code messages and tests name steps 0, 12, 13, 22, 23 and 25 of the guide: each number appears once, and none is
    missing from 0 to the last. (An earlier version of the guide also tagged each step with the test that checks
    it; the tags are gone, the tests that read the guide's steps stay below.)"""
    numbers = [int(re.match(r"^\s*(\d+)\.", s).group(1)) for s in _steps()]
    assert len(numbers) == len(set(numbers)), sorted(n for n in numbers if numbers.count(n) > 1)
    assert sorted(numbers) == list(range(max(numbers) + 1)), numbers


def test_testbed_guide_states_the_launch_rules():
    text = GUIDE.read_text()
    for needle in ("rerun", "stop", "5 min", "6d2e802e171917cf", "50264c1d0797b9eb",
                   "deterministic bundle sha256", "--after-wipe"):
        assert needle in text, needle
    assert not re.search(r"sealed (bundle|tarball)|bundle[^.\n]{0,40}\bsealed\b", text, re.I)
    stop = text[text.index("## Stop"):]
    order = [stop.index(k) for k in ("wipe-job", "preflight.py --after-wipe", "Stop the server")]
    clear = stop.index("lear")  # "Clear"/"clear" the launcher cell
    assert order[0] < clear < order[1] < order[2], "Stop order: wipe-job, clear+save, preflight --after-wipe, stop"


SEAL_COMMAND = ("python3 make_blob.py --self-check <make_blob.py sha256> <blob.py sha256> seal "
                "~/.config/clara/jobs/lora-gemma-2-2b-dolly.key --to age1...")


def test_step_0_v2_checks_the_sealed_path_and_diagnoses_the_panel_in_one_cell():
    """On the testbed only cell execution is known to work: step 0 is one typed cell whose Python half dry-runs the
    sealed path (and alone decides go or stop) and whose JavaScript half diagnoses the panel's channel under both
    subprotocols in one summary line with hard timeouts."""
    text = GUIDE.read_text()
    step0 = " ".join(next(s for s in _steps() if re.match(r"^\s*0\.\s", s)).split())
    for needle in ("bella sealed ok", "bella step0:", "Anything but `bella sealed ok`: stop the server at once and "
                   "record the output; nothing else runs", "nothing from the bundle", "register_target(\"bella_probe\"",
                   "get_connection_file()", "bellaProbe([])", "bellaProbe([BELLA_V1])", "kernel_info_request",
                   "api/sessions", "api/terminals", "terminals yes|no", "RTC", "setTimeout(finish, 5000)",
                   "within(bellaProbe([]), 6000, null)", "jupyterapp", "appVersion", "decides nothing"):
        assert needle in step0, needle
    section = " ".join(text[text.index("## Step 0"):text.index("## Start")].split())
    assert "`terminals no`" in section
    assert "ipywidgets.Password()" not in text and "Save Widget State Automatically" not in text
    assert text.index("## Step 0") < text.index("## Start") and "no standalone session" in " ".join(text.split())
    assert "job name:" not in text and "hidden prompt (the notebook's password box)" not in text


def test_launch_steps_follow_the_sealed_flow():
    text = GUIDE.read_text()
    flat = " ".join(text.split())
    launch = " ".join(next(s for s in _steps() if re.match(r"^\s*12\.\s", s)).split())
    for needle in ("launch: seal the blob to age1... (key id <16 hex>); paste it into BELLA_SEALED and run this cell "
                   "again", "the key id must be the cell's", "between the two `\"\"\"` of `BELLA_SEALED = \"\"\"`",
                   "launch: sealed blob refused: <check>; nothing ran", "a fresh key", "never the paste",
                   "launch: bundle sha256 <64 hex> verified", "exits 3", "exits 5", "step 23 clears it",
                   "launch: sealed path unavailable"):
        assert needle in launch, needle
    assert flat.count(SEAL_COMMAND) == 1 and SEAL_COMMAND in launch
    clear = " ".join(next(s for s in _steps() if re.match(r"^\s*23\.\s", s)).split())
    for needle in ("Clear the sealed paste", "refuses the launcher and its checkpoint", "BELLA_SEALED is not empty",
                   "outputs not cleared", "save the notebook", "as shipped"):
        assert needle in clear, needle
    rerun = " ".join(next(s for s in _steps() if re.match(r"^\s*18\.\s", s)).split())
    assert "clear `BELLA_SEALED` back to empty" in rerun and "fresh `launch: seal the blob to ...` line" in rerun
    assert "secrets box" not in text and "launch: panel never connected" not in text
    assert "bundle sha256 <64 hex|none>; <rerun|stop>" in flat


def test_the_guide_seal_command_is_make_blobs_seal(tmp_path):
    """The command as typed, with the self-check hashes of this tree and a real recipient, parses to make_blob's seal
    and refuses a pipe before any prompt (the terminal path is tests/test_sealed.py)."""
    import shlex
    import subprocess
    import sys

    import hashlib

    sha = {n: hashlib.sha256((lib.BELLA / "keys" / n).read_bytes()).hexdigest() for n in ("make_blob.py", "blob.py")}
    cmd = SEAL_COMMAND.replace("<make_blob.py sha256>", sha["make_blob.py"]).replace("<blob.py sha256>", sha["blob.py"])
    argv = shlex.split(cmd.replace("age1...", "age1qypqxpq9qcrsszg2pvxq6rs0zqg3yyc5z5tpwxqergd3c8g7rusqmwn7f2"))
    assert argv[:2] == ["python3", "make_blob.py"]
    key = tmp_path / "lora-gemma-2-2b-dolly.key"
    argv = [sys.executable, str(lib.BELLA / "keys" / "make_blob.py"), *argv[2:]]
    argv[argv.index("~/.config/clara/jobs/lora-gemma-2-2b-dolly.key")] = str(key)
    r = subprocess.run(argv, capture_output=True, text=True, input="", timeout=lib.T(60))
    assert "make_blob: self-check passed" in r.stderr and r.returncode == 2, r.stderr
    assert "stdout is a file or a pipe" in r.stderr and r.stdout == ""


def test_terminal_fallback_is_unavailable_here_and_keeps_the_stop_steps():
    """The terminal launch stays opt-in; the testbed offers no terminals, so the guide says it is unavailable. It
    gives the one command verbatim, the history rule, the unmeasured cull and the same Stop."""
    text = GUIDE.read_text()
    flat = " ".join(text.split())
    assert text.index("## Step 0") < text.index("## Stop") < text.index("## Fallback: terminal launch")
    section = text[text.index("## Fallback: terminal launch"):text.index("## What leaves the testbed")]
    body = " ".join(section.split())
    command = ("env -u HISTFILE HISTSIZE=0 /tmp/clara-$(id -u)/venv/bin/python -B /tmp/clara-$(id -u)/bella/launch.py "
               "lora --terminal --secrets --setup --assistant-disabled-confirmed --config "
               "/tmp/clara-$(id -u)/bella/jobs/lora-gemma-2-2b-dolly.toml --max-minutes 40")
    assert section.count(command) == 1 and flat.count(command) == 1
    for needle in ("**Unavailable on the testbed**", "`terminals no`",
                   "`unset HISTFILE`", "**The cull is unmeasured here.**", "Keep the browser tab with the terminal open",
                   "stop at the first sign of a cull", "Stop is steps 22-27",
                   "type `python3`", "the image interpreter", "BELLA_SESSION_START_UTC", "nothing is echoed",
                   "changes nothing in the cell"):
        assert needle in body, needle
    assert body.index("`unset HISTFILE`") < body.index(command)


def _step(n):
    return " ".join(next(s for s in _steps() if s.startswith(f"{n}. ")).split())


def test_spawn_is_the_8_h_a100_preset_and_the_launcher_is_told_its_length():
    """The session is spawned from the A100 preset (4 CPU, 16 GB RAM, 8 h), the custom profile 16/32 the
    alternative; launch.py counts 4 h unless BELLA_SESSION_HOURS
    says otherwise, so the step that gives it the start also gives it 8 h. Host RAM on that preset is unmeasured
    until lora.py's host peak is read from the decrypted record."""
    import launch

    spawn, start = _step(8), _step(10)
    preset, alt = spawn.index("the A100 preset"), spawn.index("the custom profile")
    assert preset < alt and "**8 h**" in spawn[preset:alt] and "4 CPU, 16 GB RAM" in spawn[preset:alt], spawn
    assert "16 CPU, 32 GB RAM" in spawn[alt:], spawn
    assert "host RAM on the 16 GB preset is unmeasured" in spawn and "`host_max_rss_bytes`" in spawn, spawn
    assert '"host_max_rss_bytes"' in (lib.BELLA / "lora.py").read_text()
    assert "`%env BELLA_SESSION_HOURS=8`" in start and "BELLA_SESSION_START_UTC" in start, start
    assert launch.SESSION_HOURS == 4.0
    assert launch.time_left({"BELLA_SESSION_HOURS": "8"}, proc=lib.BELLA / "no-such-proc")[1] == "8h"
    fallback = " ".join(GUIDE.read_text().split("## Fallback: terminal launch", 1)[1].split())
    assert "`export BELLA_SESSION_HOURS=8`" in fallback


def test_step_14_records_the_image_owner_line_from_the_operator_not_the_cell():
    """The `run: image-owner: ...` line is the panel's only (run.sh's stdout); what counts is the encrypted run
    record's `image-owner:` line, read on the operator host after the session."""
    step = _step(14)
    assert "`run: image-owner: tofu uid=N sha256=H" in step and "commit: owner_uid = N, accepted_sha256 entry" in step
    assert "panel-only" in step and "decrypted run record on the operator host" in step and "not from the cell" in step, step
    text = (lib.BELLA / "run.sh").read_text()
    assert 'echo "run: image-owner: $img_label uid=$img_uid sha256=$img_sha' in text and "to pin it, commit}" in text
    assert 'log "image-owner: $img_label uid=$img_uid sha256=$img_sha"' in text


def test_step_14_names_the_single_uid_namespace_record_lines():
    """In a single-uid user namespace: the self-ro and userns-single-uid lines, panel and record, as
    run.sh prints and logs them."""
    step = _step(14)
    for needle in ("`run: image-owner: self-ro uid=N sha256=H (heuristic: immutable from inside this mount namespace; "
                   "the host's platform staff can change it) ...`", "userns-single-uid (heuristic: any process of this user can "
                   "change it)`", "`image-owner: self-ro uid=N sha256=H`",
                   "`image venv: userns-single-uid (heuristic: any process of this user can change it)`"):
        assert needle in step, needle
    text = (lib.BELLA / "run.sh").read_text()
    assert 'log "image venv: $venv_label"' in text
    assert 'venv_label="userns-single-uid (heuristic: any process of this user can change it)"' in text


def test_stop_job_and_every_typed_command_name_the_venv_on_local_disk():
    """The session venv is /tmp/clara-<uid>/venv, never ~/.cache/clara/venv on the network filesystem
    home. runlock.STOP_CMD, the testbed guide and README.md type it as IPython passes it to the shell, `$(id -u)` intact."""
    import runlock

    py = "/tmp/clara-$(id -u)/venv/bin/python"
    assert runlock.STOP_CMD == "!BELLA_JOB={job} " + py + " -I -B /tmp/clara-$(id -u)/bella/crypto.py stop-job"
    for name in ("TESTBED.md", "README.md"):
        text = (lib.BELLA / name).read_text()
        assert "~/.cache/clara/venv/bin/python" not in text and "cache/clara/venv/" not in text, name
    text = GUIDE.read_text()
    assert text.count(py) >= 4, text.count(py)  # stop-job (12), preflight --after-wipe (24), the terminal launch
    assert runlock.STOP_CMD.format(job="lora-gemma-2-2b-dolly") in text
    step = _step(13)
    for needle in ("/tmp/clara-<uid>/venv", "a network filesystem", "~/.cache/clara/venv.bella-setup-ok", "records the venv's path",
                   "(refuse:venv-place)"):
        assert needle in step, needle


def test_the_bundle_runs_from_local_disk_in_every_typed_command():
    """From the network-mounted home (~/.cache/clara) the contract suite was still in phase=test after 1 h 55
    min; 707 s from /tmp. The launcher cell unpacks into /tmp/clara-<uid>/bella, so STOP_CMD, every command the
    testbed guide and README type and step 25's removal name the bundle there; the record and the outputs stay in the cache;
    ~/.cache/clara/bella is named only as an earlier layout's stale copy."""
    import runlock

    bundle = "/tmp/clara-$(id -u)/bella/"
    assert bundle + "crypto.py stop-job" in runlock.STOP_CMD
    for name in ("TESTBED.md", "README.md"):
        text = (lib.BELLA / name).read_text()
        legacy = [ln for ln in text.splitlines() if "~/.cache/clara/bella" in ln]
        assert all("stale copy" in ln or "earlier session" in ln for ln in legacy), (name, legacy)
    for n, cmd in ((22, bundle + "crypto.py wipe-job"), (24, bundle + "preflight.py --after-wipe")):
        assert "`!" in _step(n) and cmd in _step(n), n
    step12, step25 = _step(12), _step(25)
    assert "`~/.cache/clara/bundle.sha256`" in step12 and "removes `/tmp/clara-<uid>/bella`" in step12, step12
    assert "(refuse:bundle-place)" in step12 and "phase=test" in step12
    assert "`!rm -rf /tmp/clara-$(id -u)/bella`" in step25 and "`!rm -rf ~/.cache/clara/bella`" in step25, step25
    assert "outside the synced home" in step25 and "git-ignored cache" not in step25
